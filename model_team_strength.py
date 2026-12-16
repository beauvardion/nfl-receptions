# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 9: THE MODEL'S OWN SPREAD AND TOTAL
#
#  WHAT IT DOES
#    Until now the game simulator (Phase 3) scaled each team's scoring to the betting
#    market's spread and total. This phase builds the model's OWN expected points for every
#    team-game, from football data only (no betting lines), so the simulator can show the
#    model's real opinion of every spread, total and moneyline.
#
#    1. Per-game measures from play-by-play (garbage time down-weighted, kneels/spikes out):
#       pass EPA per dropback, rush EPA per rush, success rate, points per drive, drives,
#       points.
#    2. Dynamic team ratings: for each measure a Kalman filter tracks every team's offense
#       and defense rating (plus the league average and home-field edge) week by week. Each
#       game updates the ratings; between weeks they drift (random walk); between seasons
#       they shrink toward average. Passing also tracks each QUARTERBACK's own rating,
#       which follows him between teams, so a change of starter (Purdy -> Jones) changes the
#       forecast. Every forecast uses only games before it.
#       The filter's settings (how fast ratings move, how much they shrink in the off-season,
#       how noisy a game is) are fitted by maximum likelihood on earlier seasons only.
#    3. Points model: each team's points from the ratings' forecasts for that matchup, the
#       projected QB, rest, travel, weather, division game, ... (refitted every week on a
#       rolling window, earlier games only). Margin and total come from the two teams.
#    4. Validation against the closing line on held-out seasons, a leakage test and a test
#       that the weekly run gives the same numbers as the backtest.
#
#  RUN
#    .venv\Scripts\python.exe model_team_strength.py              full history + upcoming
#    .venv\Scripts\python.exe model_team_strength.py --upcoming   upcoming games (weekly run)
#
#  OUTPUT (data/strength/)
#    team_game_strength.parquet   one row per team-game: ratings, the model's expected points,
#                                 margin and total (pregame), and the result when played
#    strength_params.json, validation_report.txt
# =============================================================================

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
FEAT = HERE / "data" / "features"
OUT = HERE / "data" / "strength"
LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


# ============================================================================ 1. per-game measures
GARBAGE_W = 0.35          # weight of plays when the offense's win chance is below 10% or above 90%


def game_measures():
    """One row per team-game (offense = team): sums and counts of each measure, from play-by-play."""
    frames = []
    for f in sorted((NFLV / "pbp").glob("pbp_*.parquet")):
        p = pl.read_parquet(f, columns=["game_id", "season", "week", "posteam", "defteam", "play_type", "epa", "success",
                                        "wp", "qb_dropback", "rush_attempt", "qb_kneel", "qb_spike", "passer_player_id",
                                        "fixed_drive", "fixed_drive_result", "two_point_attempt"])
        p = p.filter(pl.col("posteam").is_not_null() & pl.col("epa").is_not_null()
                     & pl.col("play_type").is_in(["pass", "run"]) & (pl.col("qb_kneel") != 1) & (pl.col("qb_spike") != 1)
                     & (pl.col("two_point_attempt") != 1))
        p = p.with_columns(pl.when(pl.col("wp").is_between(0.10, 0.90)).then(1.0).otherwise(GARBAGE_W).alias("w"))
        db = pl.col("qb_dropback") == 1
        ru = (pl.col("rush_attempt") == 1) & ~db
        agg = p.group_by("game_id", "posteam").agg(
            (pl.col("epa") * pl.col("w")).filter(db).sum().alias("pass_epa_sum"), pl.col("w").filter(db).sum().alias("pass_n"),
            (pl.col("epa") * pl.col("w")).filter(ru).sum().alias("rush_epa_sum"), pl.col("w").filter(ru).sum().alias("rush_n"),
            (pl.col("success") * pl.col("w")).sum().alias("succ_sum"), pl.col("w").sum().alias("succ_n"),
            pl.col("passer_player_id").filter(db).drop_nulls().mode().first().alias("passer"))
        dr = (pl.read_parquet(f, columns=["game_id", "posteam", "fixed_drive", "fixed_drive_result"])
              .filter(pl.col("posteam").is_not_null() & pl.col("fixed_drive").is_not_null())
              .unique(["game_id", "posteam", "fixed_drive"])
              .group_by("game_id", "posteam").agg(
                  pl.len().alias("drives_n"),
                  (pl.when(pl.col("fixed_drive_result") == "Touchdown").then(6.95)
                   .when(pl.col("fixed_drive_result") == "Field goal").then(3.0).otherwise(0.0)).sum().alias("dpts_sum")))
        # special teams: net EPA on kicks, punts and returns (+ when the team kicks/punts well or returns well)
        st = (pl.read_parquet(f, columns=["game_id", "posteam", "defteam", "play_type", "epa"])
              .filter(pl.col("play_type").is_in(["field_goal", "punt", "kickoff", "extra_point"]) & pl.col("epa").is_not_null()))
        st = pl.concat([st.select("game_id", pl.col("posteam").alias("t"), pl.col("epa")),
                        st.select("game_id", pl.col("defteam").alias("t"), (-pl.col("epa")).alias("epa"))]).filter(
            pl.col("t").is_not_null()).group_by("game_id", "t").agg(pl.col("epa").sum().alias("st_epa")).rename({"t": "posteam"})
        frames.append(agg.join(dr, on=["game_id", "posteam"], how="left").join(st, on=["game_id", "posteam"], how="left"))
    m = pl.concat(frames).rename({"posteam": "team"})
    return m.with_columns(pl.col("drives_n").fill_null(0))


# ============================================================================ 2. dynamic ratings (Kalman filter)
# Each measure: y(team A's offense, game g) = mu + hfa*home_A + off_A + def_B (+ qb_Q for passing) + noise.
# The noise variance is sig2 / n for a per-play average with n (weighted) plays.
MEASURES = {
    # name: (sum column, count column, per_play, uses QB)
    "pass_epa": ("pass_epa_sum", "pass_n", True, True),
    "rush_epa": ("rush_epa_sum", "rush_n", True, False),
    "success": ("succ_sum", "succ_n", True, False),
    "ppd": ("dpts_sum", "drives_n", True, True),
    "drives": ("drives_n", None, False, False),
    "points": ("points", None, False, True),
    "st_epa": ("st_epa", None, False, False),
}
TUNE_SEASONS = (2018, 2021)        # settings fitted by likelihood on these seasons (2016-17 = warm-up)


def game_table():
    """Team-games in time order with both teams' measures, the projected QB (forecast) and the actual passer
    (rating update). Upcoming games are included (no measures)."""
    tg = pl.read_parquet(FEAT / "team_games.parquet").select(
        "game_id", "season", "week", "wi", "gameday", "team", "opponent", "is_home", "neutral", "played", "points",
        "qb_id", "qb_actual")
    gm = pl.read_parquet(OUT / "game_measures.parquet") if (OUT / "game_measures.parquet").exists() else game_measures()
    t = tg.join(gm, on=["game_id", "team"], how="left").with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), pl.col("wi").cast(pl.Int32),
        pl.when(pl.col("neutral").cast(pl.Boolean, strict=False).fill_null(False)).then(0.0)
        .otherwise(pl.when(pl.col("is_home").cast(pl.Boolean, strict=False)).then(1.0).otherwise(0.0)).alias("home"),
        pl.coalesce("passer", "qb_actual").alias("qb_obs"))
    return t.sort("wi", "game_id", "team")


class Ratings:
    """Kalman filter over [mu, hfa, off x32, def x32, qb x Q]."""

    def __init__(self, teams, qbs, th, use_qb):
        self.T = {t: i for i, t in enumerate(teams)}
        self.Q = {q: i for i, q in enumerate(qbs)} if use_qb else {}
        self.nt, self.use_qb = len(teams), use_qb
        n = 2 + 2 * self.nt + len(self.Q)
        self.x = np.zeros(n)
        self.P = np.zeros((n, n))
        self.th = th
        self.x[0] = th["mu0"]
        self.P[0, 0] = th["mu0_var"]
        self.x[1] = th["hfa0"]
        self.P[1, 1] = th["hfa_var"]
        o, d = 2, 2 + self.nt
        self.io, self.id_, self.iq = o, d, 2 + 2 * self.nt
        for i in range(self.nt):
            self.P[o + i, o + i] = th["v_o"] / max(1e-9, 1 - th["rho_o"] ** 2)
            self.P[d + i, d + i] = th["v_d"] / max(1e-9, 1 - th["rho_d"] ** 2)
        self.seen_qb = set()

    def week_step(self, k=1):
        th = self.th
        di = np.diag_indices(self.nt)
        o, d = self.io, self.id_
        self.P[o:o + self.nt, o:o + self.nt][di] += k * th["q_o"]
        self.P[d:d + self.nt, d:d + self.nt][di] += k * th["q_d"]
        if self.Q:
            nq = len(self.Q)
            self.P[self.iq:, self.iq:][np.diag_indices(nq)] += k * th["q_qb"]

    def season_step(self):
        th = self.th
        r = np.ones(len(self.x))
        r[self.io:self.io + self.nt] = th["rho_o"]
        r[self.id_:self.id_ + self.nt] = th["rho_d"]
        if self.Q:
            r[self.iq:] = th["rho_qb"]
        self.x *= r
        self.P *= np.outer(r, r)
        self.P[0, 0] += th["mu_season"]
        self.P[1, 1] += th["hfa_season"]
        for i in range(self.nt):
            self.P[self.io + i, self.io + i] += th["v_o"]
            self.P[self.id_ + i, self.id_ + i] += th["v_d"]
        if self.Q:
            self.P[self.iq:, self.iq:][np.diag_indices(len(self.Q))] += th["v_qb_season"]

    def _qb_index(self, q):
        if not self.Q or q is None or q not in self.Q:
            return None
        j = self.iq + self.Q[q]
        if q not in self.seen_qb:                       # first appearance: prior for a new QB
            self.seen_qb.add(q)
            self.x[j] = self.th["m_qb_new"]
            self.P[j, :] = 0.0
            self.P[:, j] = 0.0
            self.P[j, j] = self.th["v_qb_new"]
        return j

    def h(self, team, opp, home, qb):
        idx = [0, 1, self.io + self.T[team], self.id_ + self.T[opp]]
        coef = [1.0, home, 1.0, 1.0]
        j = self._qb_index(qb)
        if j is not None:
            idx.append(j)
            coef.append(1.0)
        return np.array(idx), np.array(coef)

    def predict(self, team, opp, home, qb):
        idx, c = self.h(team, opp, home, qb)
        m = float(self.x[idx] @ c)
        v = float(c @ self.P[np.ix_(idx, idx)] @ c)
        parts = {"off": self.x[idx[2]], "def": self.x[idx[3]], "qb": self.x[idx[4]] if len(idx) > 4 else 0.0}
        return m, v, parts

    def update(self, team, opp, home, qb, y, r):
        idx, c = self.h(team, opp, home, qb)
        Ph = self.P[:, idx] @ c
        s = float(c @ Ph[idx]) + r
        e = y - float(self.x[idx] @ c)
        k = Ph / s
        self.x += k * e
        self.P -= np.outer(k, Ph)
        return e, s


def run_filter(T, name, th, collect=False):
    """Runs one measure's filter through all team-games in time order. Every row gets its forecast made
    with the ratings as they stood BEFORE its week (so before the game). Returns (loglik on tuning seasons,
    forecasts)."""
    sum_c, n_c, per_play, use_qb = MEASURES[name]
    teams = sorted(set(T["team"].to_list()))
    qbs = sorted(set(q for q in T["qb_obs"].to_list() + T["qb_id"].to_list() if q)) if use_qb else []
    R = Ratings(teams, qbs, th, use_qb)
    cols = T.select("season", "wi", "team", "opponent", "home", "qb_id", "qb_obs", "played", sum_c,
                    *( [n_c] if n_c else [])).to_dict(as_series=False)
    nrow = len(cols["season"])
    pred_m, pred_v, p_off, p_def, p_qb = (np.full(nrow, np.nan) for _ in range(5))
    ll, n_ll = 0.0, 0
    last_season, last_wi = None, None
    i = 0
    while i < nrow:
        s, wi = cols["season"][i], cols["wi"][i]
        if last_season is not None and s != last_season:
            R.season_step()
        elif last_wi is not None:
            R.week_step(max(1, wi - last_wi))
        j = i
        while j < nrow and cols["wi"][j] == wi:
            j += 1
        # forecasts for the whole week first (ratings before the week) ...
        for k in range(i, j):
            m, v, parts = R.predict(cols["team"][k], cols["opponent"][k], cols["home"][k], cols["qb_id"][k])
            pred_m[k], pred_v[k] = m, v
            p_off[k], p_def[k], p_qb[k] = parts["off"], parts["def"], parts["qb"]
        # ... then the week's results update the ratings
        for k in range(i, j):
            if not cols["played"][k] or cols[sum_c][k] is None:
                continue
            n = cols[n_c][k] if n_c else 1.0
            if n is None or n <= 0:
                continue
            y = cols[sum_c][k] / n if per_play else float(cols[sum_c][k])
            r = th["sig2"] / n if per_play else th["sig2"]
            e, sv = R.update(cols["team"][k], cols["opponent"][k], cols["home"][k], cols["qb_obs"][k], y, r)
            if TUNE_SEASONS[0] <= s <= TUNE_SEASONS[1]:
                ll += -0.5 * (np.log(2 * np.pi * sv) + e * e / sv)
                n_ll += 1
        last_season, last_wi = s, wi
        i = j
    out = None
    if collect:
        out = pl.DataFrame({f"{name}_pred": pred_m, f"{name}_pvar": pred_v, f"{name}_off": p_off,
                            f"{name}_def": p_def, f"{name}_qb": p_qb})
    return ll / max(n_ll, 1), out


# typical size of each measure: (league mean, team-rating variance, per-play or per-game noise variance)
SCALE = {"pass_epa": (0.05, 0.01, 2.2), "rush_epa": (-0.05, 0.003, 1.3), "success": (0.44, 0.001, 0.25),
         "ppd": (2.0, 0.15, 8.0), "drives": (11.2, 0.3, 1.8), "points": (22.5, 20.0, 95.0), "st_epa": (0.0, 0.3, 9.0)}
FREE = ["q_o", "q_d", "rho_o", "rho_d", "v_o", "v_d", "sig2", "hfa0", "mu_season"]   # hfa0 kept for the vector's shape; not used
FREE_QB = ["q_qb", "rho_qb", "v_qb_season", "v_qb_new", "m_qb_new"]


def theta_from(name, z):
    mu, vt, vn = SCALE[name]
    keys = FREE + (FREE_QB if MEASURES[name][3] else [])
    p = dict(zip(keys, z))
    sig = lambda u: 1 / (1 + np.exp(-u))
    th = {"mu0": mu, "mu0_var": (abs(mu) + np.sqrt(vt)) ** 2, "hfa_var": vt * 25, "hfa_season": vt * 0.01,
          "q_o": vt * np.exp(p["q_o"]), "q_d": vt * np.exp(p["q_d"]), "rho_o": sig(p["rho_o"]), "rho_d": sig(p["rho_d"]),
          "v_o": vt * np.exp(p["v_o"]), "v_d": vt * np.exp(p["v_d"]), "sig2": vn * np.exp(p["sig2"]),
          "hfa0": 0.0, "mu_season": vt * np.exp(p["mu_season"])}   # home edge starts neutral, wide prior
    if MEASURES[name][3]:
        th.update({"q_qb": vt * np.exp(p["q_qb"]), "rho_qb": sig(p["rho_qb"]), "v_qb_season": vt * np.exp(p["v_qb_season"]),
                   "v_qb_new": vt * np.exp(p["v_qb_new"]), "m_qb_new": np.sqrt(vt) * p["m_qb_new"]})
    else:
        th.update({"q_qb": 0, "rho_qb": 1, "v_qb_season": 0, "v_qb_new": 0, "m_qb_new": 0})
    return th


def z_start(name):
    z = {"q_o": np.log(0.03), "q_d": np.log(0.03), "rho_o": 0.5, "rho_d": 0.0, "v_o": np.log(0.5), "v_d": np.log(0.5),
         "sig2": 0.0, "hfa0": 0.3, "mu_season": np.log(0.05)}
    if MEASURES[name][3]:
        z.update({"q_qb": np.log(0.02), "rho_qb": 1.5, "v_qb_season": np.log(0.2), "v_qb_new": np.log(1.0), "m_qb_new": -0.5})
    return np.array(list(z.values()))


def tune(T, name):
    """Maximum likelihood (one-step-ahead forecast errors) on the tuning seasons only."""
    f = lambda z: -run_filter(T, name, theta_from(name, z))[0]
    z0 = z_start(name)
    best = minimize(f, z0, method="Nelder-Mead", options={"maxiter": 900, "xatol": 1e-3, "fatol": 1e-6, "adaptive": True})
    best = minimize(f, best.x, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-6, "adaptive": True})
    return best.x, -best.fun


# ============================================================================ injuries: share of usual snaps missing
POS_GROUP = {"T": "ol", "G": "ol", "C": "ol", "OT": "ol", "OG": "ol", "OL": "ol", "WR": "rec", "TE": "rec", "RB": "rb", "FB": "rb",
             "DE": "dl", "DT": "dl", "NT": "dl", "DL": "dl", "LB": "lb", "OLB": "lb", "ILB": "lb", "MLB": "lb",
             "CB": "db", "S": "db", "FS": "db", "SS": "db", "DB": "db"}
GROUPS = ["ol", "rec", "rb", "dl", "lb", "db"]


def injury_burden():
    """For each team-game: the summed recent snap share (last 4 games before this one, offense or defense)
    of players listed Out or Doubtful on that week's injury report, by position group. QBs are left out
    (the projected starting QB is handled by the QB ratings)."""
    snaps = pl.concat([pl.read_parquet(f, columns=["game_id", "season", "week", "pfr_player_id", "position", "team",
                                                   "offense_pct", "defense_pct"])
                       for f in sorted((NFLV / "snap_counts").glob("*.parquet"))], how="diagonal_relaxed")
    players = pl.read_parquet(NFLV / "players" / "players.parquet").select("gsis_id", "pfr_id").drop_nulls()
    players = players.filter(pl.col("pfr_id").is_unique())
    snaps = snaps.join(players, left_on="pfr_player_id", right_on="pfr_id", how="inner").with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
        pl.max_horizontal(pl.col("offense_pct").fill_null(0), pl.col("defense_pct").fill_null(0)).alias("share"),
        pl.col("position").replace_strict(POS_GROUP, default=None).alias("grp"))
    tg = pl.read_parquet(FEAT / "team_games.parquet").select("game_id", "season", "week", "wi", "team").with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    snaps = snaps.join(tg.select("game_id", "team", "wi"), on=["game_id", "team"], how="inner")
    inj = pl.concat([pl.read_parquet(f, columns=["season", "week", "team", "gsis_id", "position", "report_status"])
                     for f in sorted((NFLV / "injuries").glob("*.parquet"))], how="diagonal_relaxed").with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    out = inj.filter(pl.col("report_status").is_in(["Out", "Doubtful"]) & (pl.col("position") != "QB")).unique(
        ["season", "week", "gsis_id"])
    out = out.join(tg, on=["season", "week", "team"], how="inner")
    # each listed player's recent share: his last 4 games with this team before this game
    hist = snaps.select("gsis_id", "team", pl.col("wi").alias("wi_s"), "share", "grp")
    j = out.select("game_id", "team", "wi", "gsis_id").join(hist, on=["gsis_id", "team"], how="inner").filter(
        pl.col("wi_s") < pl.col("wi"))
    j = (j.sort("wi_s", descending=True).group_by("game_id", "team", "gsis_id")
         .agg(pl.col("share").head(4).mean().alias("share"), pl.col("grp").drop_nulls().first().alias("grp"),
              pl.col("wi_s").max().alias("last")))
    j = j.join(tg.select("game_id", "team", "wi"), on=["game_id", "team"]).filter(pl.col("wi") - pl.col("last") <= 8)
    burden = j.filter(pl.col("grp").is_not_null()).group_by("game_id", "team").agg(
        *[pl.col("share").filter(pl.col("grp") == g).sum().alias(f"inj_{g}") for g in GROUPS])
    return tg.select("game_id", "team").join(burden, on=["game_id", "team"], how="left").fill_null(0.0)


# ============================================================================ 3. points model
CONTEXT = ["home", "rest_diff", "short_week", "travel_k", "tz_shift_hours", "wind_effective", "precip_effective", "cold",
           "indoor", "div_game", "primetime", "international", "qb_changed", "qb_log_exp"]
INJ_OWN = ["inj_ol", "inj_rec", "inj_rb"]            # own offense missing
INJ_OPP = ["opp_inj_dl", "opp_inj_lb", "opp_inj_db"]  # opponent defense missing
EVAL_FROM = 2018


def feature_table(T, F):
    """T = game_table rows, F = their rating forecasts (same order). Adds the opponent's offense forecasts,
    context and injuries. One row per team-game; the target is the team's points."""
    tg = pl.read_parquet(FEAT / "team_games.parquet").select(
        "game_id", "team", "rest_days", "opp_rest_days", "short_week", "travel_km", "tz_shift_hours", "wind_effective",
        "precip_effective", "wx_temp_f", "indoor", "div_game", "primetime", "international", "qb_changed",
        "qb_career_dropbacks", "points_allowed")
    inj = pl.read_parquet(OUT / "injury_burden.parquet") if (OUT / "injury_burden.parquet").exists() else injury_burden()
    D = pl.concat([T, F], how="horizontal")
    preds = [c for c in F.columns if c.endswith("_pred") or c.endswith("_pvar")]
    opp = D.select("game_id", pl.col("team").alias("opponent"), *[pl.col(c).alias(f"opp_{c}") for c in preds])
    D = D.join(opp, on=["game_id", "opponent"], how="left").join(tg, on=["game_id", "team"], how="left")
    D = D.join(inj, on=["game_id", "team"], how="left").join(
        inj.select("game_id", pl.col("team").alias("opponent"), *[pl.col(f"inj_{g}").alias(f"opp_inj_{g}") for g in GROUPS]),
        on=["game_id", "opponent"], how="left")
    D = D.with_columns(
        (pl.col("rest_days").fill_null(7) - pl.col("opp_rest_days").fill_null(7)).clip(-7, 7).alias("rest_diff"),
        (pl.col("travel_km").fill_null(0) / 1000).alias("travel_k"),
        pl.when(pl.col("indoor").cast(pl.Boolean, strict=False).fill_null(False)).then(0.0)
        .otherwise((45 - pl.col("wx_temp_f").fill_null(60)).clip(0, 40) / 10).alias("cold"),
        (pl.col("qb_career_dropbacks").fill_null(0) + 1).log().alias("qb_log_exp"),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in ("short_week", "indoor", "div_game", "primetime", "international",
                                                              "qb_changed", "tz_shift_hours", "wind_effective",
                                                              "precip_effective")])
    return D.with_columns([pl.col(c).fill_null(0.0) for c in CONTEXT + INJ_OWN + INJ_OPP])


def x_cols(F):
    own = [c for c in F.columns if c.endswith("_pred")]
    return own + [f"opp_{c}" for c in own if c.split("_pred")[0] in ("ppd", "drives", "points", "pass_epa")] + CONTEXT + INJ_OWN + INJ_OPP


def ridge_fit(X, y, w, lam):
    mu, sd = np.average(X, axis=0, weights=w), np.sqrt(np.average((X - np.average(X, axis=0, weights=w)) ** 2, axis=0, weights=w)) + 1e-9
    Z = (X - mu) / sd
    ym = np.average(y, weights=w)
    A = Z.T @ (Z * w[:, None]) + lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Z.T @ (w * (y - ym)))
    return lambda Xn: ym + ((Xn - mu) / sd) @ b, b


def walk_forward(D, cols, lam, half_life, first_season=2017, offset="points_pred"):
    """Refit every week on earlier team-games only (from first_season), with older games down-weighted
    (half-life in weeks). Returns the pregame points forecast for every team-game from EVAL_FROM."""
    wi = D["wi"].to_numpy()
    season = D["season"].to_numpy()
    played = D["played"].to_numpy()
    X = D.select(cols).to_numpy().astype(float)
    off = D[offset].to_numpy().astype(float) if offset else np.zeros(D.height)
    y = D["points"].to_numpy().astype(float) - off      # learn corrections to the points rating
    pred = np.full(D.height, np.nan)
    ok = np.isfinite(X).all(1)
    for w_now in np.unique(wi[season >= EVAL_FROM]):
        tr = played & ok & (wi < w_now) & (season >= first_season) & np.isfinite(y)
        te = (wi == w_now) & ok
        if not te.any() or tr.sum() < 500:
            continue
        wts = 0.5 ** ((w_now - wi[tr]) / half_life)
        f, _ = ridge_fit(X[tr], y[tr], wts, lam)
        pred[te] = off[te] + f(X[te])
    return pred


def game_scores(D, pred):
    """Margin and total per game from the two teams' forecasts; with results for the played games."""
    d = D.select("game_id", "season", "week", "team", "opponent", "home", "played", "points").with_columns(pl.Series("pts_pred", pred))
    h = d.filter(pl.col("home") == 1)
    if h.height < d.height // 2:      # neutral-site games: use the schedule's home team
        h = d.join(pl.read_parquet(FEAT / "games.parquet").select("game_id", pl.col("home_team").alias("team")),
                   on=["game_id", "team"], how="inner")
    a = d.select("game_id", pl.col("team").alias("opponent"), pl.col("pts_pred").alias("opp_pred"), pl.col("points").alias("opp_points"))
    g = h.join(a, on=["game_id", "opponent"], how="inner")
    return g.with_columns((pl.col("pts_pred") - pl.col("opp_pred")).alias("m_pred"), (pl.col("pts_pred") + pl.col("opp_pred")).alias("t_pred"),
                          (pl.col("points") - pl.col("opp_points")).alias("margin"), (pl.col("points") + pl.col("opp_points")).alias("total"))


def all_forecasts(T, params):
    """Every measure's pregame forecast for every team-game (same row order as T)."""
    return pl.concat([run_filter(T, name, theta_from(name, np.array(params[name]["z"])), collect=True)[1]
                      for name in MEASURES], how="horizontal")


# ============================================================================ 4. margin and total (game level), blend, output
BASE6 = ["pass_epa", "rush_epa", "success", "ppd", "drives", "points"]
# chosen on 2018-2021 only (leave-one-season-out); special teams and most context items made it worse there
MARGIN_X = [f"d_{k}" for k in BASE6] + ["d_inj_rec", "d_inj_ol", "wk18_dpts", "wk18_dppd"]
TOTAL_X = [f"s_{k}" for k in BASE6] + ["indoor_f", "cold", "s_inj_db", "s_inj_dl"]
RIDGE_LAM, HALF_LIFE = 10.0, 520          # weeks; results barely depend on either (checked on 2018-2021)
TRAIN_FROM, PRED_FROM = 2017, 2018         # 2016 is the ratings' warm-up season


def game_frame(D):
    """One row per game (home team's view; the schedule's home team at neutral sites) with matchup
    differences (d_) and sums (s_) of the two teams' forecasts."""
    g = pl.read_parquet(FEAT / "games.parquet").select("game_id", "home_team", "spread_line", "total_line")
    H = D.join(g.select("game_id", pl.col("home_team").alias("team")), on=["game_id", "team"], how="inner")
    A = D.select("game_id", *[pl.col(c).alias("a_" + c) for c in D.columns if c != "game_id"])
    G = H.join(A, left_on=["game_id", "opponent"], right_on=["game_id", "a_team"], how="inner").join(
        g.select("game_id", "spread_line", "total_line"), on="game_id", how="left")
    G = G.with_columns((pl.col("points") - pl.col("a_points")).alias("margin"), (pl.col("points") + pl.col("a_points")).alias("total"),
                       *[(pl.col(f"{k}_pred") - pl.col(f"a_{k}_pred")).alias(f"d_{k}") for k in MEASURES],
                       *[(pl.col(f"{k}_pred") + pl.col(f"a_{k}_pred")).alias(f"s_{k}") for k in MEASURES],
                       *[(pl.col(f"inj_{x}") - pl.col(f"a_inj_{x}")).alias(f"d_inj_{x}") for x in GROUPS],
                       *[(pl.col(f"inj_{x}") + pl.col(f"a_inj_{x}")).alias(f"s_inj_{x}") for x in GROUPS],
                       pl.col("indoor").cast(pl.Float64).fill_null(0).alias("indoor_f"),
                       (pl.col("week") == 18).cast(pl.Float64).alias("wk18"))
    return G.with_columns((pl.col("wk18") * pl.col("d_points")).alias("wk18_dpts"), (pl.col("wk18") * pl.col("d_ppd")).alias("wk18_dppd"))


def game_walk_forward(G, cols, ycol):
    """Weekly refit on earlier played games only; a forecast for every game from PRED_FROM (upcoming too)."""
    wi, s = G["wi"].to_numpy(), G["season"].to_numpy()
    played = G["played"].to_numpy() & G[ycol].is_not_null().to_numpy()
    X = G.select(cols).to_numpy().astype(float)
    y = G[ycol].fill_null(0).to_numpy().astype(float)
    ok = np.isfinite(X).all(1)
    pred = np.full(G.height, np.nan)
    for w in np.unique(wi[s >= PRED_FROM]):
        tr = played & ok & (wi < w) & (s >= TRAIN_FROM)
        te = (wi == w) & ok
        if te.any():
            f, _ = ridge_fit(X[tr], y[tr], 0.5 ** ((w - wi[tr]) / HALF_LIFE), RIDGE_LAM)
            pred[te] = f(X[te])
    return pred


def blend_weights(G, m_pred, t_pred):
    """How far to move the market's numbers toward the model, learned week by week on earlier games:
    (result - market) regressed on (model - market), no intercept, from PRED_FROM. 0 = market only."""
    wi, s = G["wi"].to_numpy(), G["season"].to_numpy()
    played = G["played"].to_numpy()
    out = {}
    for key, pred, line, res in (("margin", m_pred, G["spread_line"].to_numpy(), G["margin"].to_numpy()),
                                 ("total", t_pred, G["total_line"].to_numpy(), G["total"].to_numpy())):
        line = np.asarray(line, float); res = np.asarray(res, float)
        x, yv = pred - line, res - line
        ok = np.isfinite(x) & np.isfinite(yv) & played
        w_all = np.full(G.height, 0.0)
        for w in np.unique(wi[s >= PRED_FROM]):
            tr = ok & (wi < w) & (s >= PRED_FROM)
            if tr.sum() >= 200:
                w_all[wi == w] = float(np.clip((x[tr] * yv[tr]).sum() / ((x[tr] ** 2).sum() + 1e-9), 0, 1))
        out[key] = w_all
    return out


def build(T=None, params=None):
    """Everything from scratch (seconds): filters -> features -> weekly game models -> blend.
    Returns (team-game table, game table)."""
    params = params or json.loads((OUT / "filter_params.json").read_text(encoding="utf-8"))
    T = T if T is not None else game_table()
    F = all_forecasts(T, params)
    D = feature_table(T, F)
    G = game_frame(D)
    mp, tp = game_walk_forward(G, MARGIN_X, "margin"), game_walk_forward(G, TOTAL_X, "total")
    W = blend_weights(G, mp, tp)
    G = G.with_columns(pl.Series("model_margin", mp), pl.Series("model_total", tp), pl.Series("w_margin", W["margin"]),
                       pl.Series("w_total", W["total"]))
    G = G.with_columns(
        (pl.col("spread_line") + pl.col("w_margin") * (pl.col("model_margin") - pl.col("spread_line"))).alias("blend_margin"),
        (pl.col("total_line") + pl.col("w_total") * (pl.col("model_total") - pl.col("total_line"))).alias("blend_total"))
    keep = ["game_id", "season", "week", "wi", "played", "team", "opponent", "model_margin", "model_total", "blend_margin",
            "blend_total", "w_margin", "w_total", "spread_line", "total_line", "margin", "total",
            "points_pred", "a_points_pred", "qb_id", "a_qb_id"]
    games = G.select([c for c in keep if c in G.columns]).rename({"team": "home_team", "opponent": "away_team"})
    # one row per team-game: the model's expected points for the team (home: (total + margin) / 2)
    h = games.select("game_id", "season", "week", "played", pl.col("home_team").alias("team"), pl.col("away_team").alias("opponent"),
                     ((pl.col("model_total") + pl.col("model_margin")) / 2).alias("model_pts"),
                     ((pl.col("blend_total") + pl.col("blend_margin")) / 2).alias("blend_pts"), pl.lit(True).alias("is_home"))
    a = games.select("game_id", "season", "week", "played", pl.col("away_team").alias("team"), pl.col("home_team").alias("opponent"),
                     ((pl.col("model_total") - pl.col("model_margin")) / 2).alias("model_pts"),
                     ((pl.col("blend_total") - pl.col("blend_margin")) / 2).alias("blend_pts"), pl.lit(False).alias("is_home"))
    tgs = pl.concat([h, a]).join(D.select("game_id", "team", "points", *[c for c in D.columns if c.endswith(("_off", "_def", "_qb"))]),
                                 on=["game_id", "team"], how="left")
    fl = [c for c, d in tgs.schema.items() if d == pl.Float64]
    tgs = tgs.with_columns([pl.col(c).fill_nan(None) for c in fl])              # "no forecast" = missing, not NaN
    games = games.with_columns([pl.col(c).fill_nan(None) for c, d in games.schema.items() if d == pl.Float64])
    return tgs.sort("season", "week", "game_id", "team"), games


def validate(games):
    for lo, hi, lab in ((2018, 2021, "2018-2021 (choices were made here)"), (2022, 2100, "2022 on (held out)")):
        E = games.filter(pl.col("played") & pl.col("spread_line").is_not_null() & (pl.col("season") >= lo) & (pl.col("season") <= hi))
        if not E.height:
            continue
        r = lambda a, b: float(np.sqrt(((E[a] - E[b]) ** 2).mean()))
        log(f"{lab}, {E.height} games. RMSE  margin: model {r('margin', 'model_margin'):.3f} | closing spread {r('margin', 'spread_line'):.3f}"
            f" | blend {r('margin', 'blend_margin'):.3f} (weight {E['w_margin'].mean():.2f});  total: model {r('total', 'model_total'):.3f}"
            f" | closing total {r('total', 'total_line'):.3f} | blend {r('total', 'blend_total'):.3f} (weight {E['w_total'].mean():.2f})")
        for key, pred, line, res in (("spread", "model_margin", "spread_line", "margin"), ("total", "model_total", "total_line", "total")):
            d = (E[pred] - E[line]).to_numpy(); rr = (E[res] - E[line]).to_numpy()
            k = np.abs(d) >= 2; win = np.sign(d[k]) == np.sign(rr[k]); push = rr[k] == 0
            log(f"   {key}: model 2+ points off the closing line in {k.sum()} games -> {int((win & ~push).sum())}-"
                f"{int((~win & ~push).sum())}-{int(push.sum())} at the close ({(win & ~push).sum() / max(1, (~push).sum()):.1%})")


def leakage_test(season, week):
    """Scramble every result from (season, week) on; forecasts up to and including that week must not change."""
    T = game_table()
    tgs0, g0 = build(T)
    wi_cut = int(T.filter((pl.col("season") == season) & (pl.col("week") == week))["wi"].min())
    rng = np.random.default_rng(7)
    fut = (T["wi"] >= wi_cut).to_numpy()
    num = [c for c in ("points", "pass_epa_sum", "rush_epa_sum", "succ_sum", "dpts_sum", "drives_n", "st_epa") if c in T.columns]
    T2 = T.with_columns([pl.Series(c, np.where(fut, rng.normal(0, 30, T.height), T[c].fill_null(0).to_numpy().astype(float)))
                         for c in num])
    T2 = T2.with_columns(pl.col("points").round(0))
    tgs1, g1 = build(T2)
    a = g0.filter(pl.col("wi") <= wi_cut).sort("game_id")
    b = g1.filter(pl.col("wi") <= wi_cut).sort("game_id")
    diff = max(float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()))) for c in ("model_margin", "model_total", "blend_margin", "blend_total"))
    changed = g0.filter(pl.col("wi") > wi_cut).sort("game_id")["model_margin"].to_numpy() - g1.filter(pl.col("wi") > wi_cut).sort("game_id")["model_margin"].to_numpy()
    log(f"LEAKAGE TEST {season} week {week}: largest change in forecasts up to that week = {diff:.2e} "
        f"(must be 0); later weeks did change (largest {np.nanmax(np.abs(changed)):.1f} points), as they should")
    return diff == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upcoming", action="store_true", help="weekly run (the whole history takes seconds, so it is redone)")
    ap.add_argument("--leakage-test", metavar="SEASON-WEEK")
    ap.add_argument("--retune", action="store_true", help="refit the filters' settings on 2018-2021 (about an hour)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.leakage_test:
        s, w = map(int, a.leakage_test.split("-"))
        ok = leakage_test(s, w)
        (OUT / "leakage_test.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
        raise SystemExit(0 if ok else 1)
    game_measures().write_parquet(OUT / "game_measures.parquet")
    injury_burden().write_parquet(OUT / "injury_burden.parquet")
    if a.retune or not (OUT / "filter_params.json").exists():
        T = game_table()
        res = {}
        for name in MEASURES:
            z, ll = tune(T, name)
            res[name] = {"z": z.tolist(), "ll": ll, "theta": {k: float(v) for k, v in theta_from(name, z).items()}}
            log(f"  tuned {name}: log-likelihood per game {ll:.4f}")
        (OUT / "filter_params.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    tgs, games = build()
    tgs.write_parquet(OUT / "team_game_strength.parquet")
    games.write_parquet(OUT / "game_strength.parquet")
    if not a.upcoming:
        validate(games)
        (OUT / "validation_report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    up = games.filter(~pl.col("played"))
    if up.height:
        nxt = up.filter((pl.col("season") * 100 + pl.col("week")) == (up["season"] * 100 + up["week"]).min())
        log(f"upcoming week: {nxt.height} games")
        for r in nxt.sort("game_id").iter_rows(named=True):
            sp = r["spread_line"]
            log(f"  {r['away_team']:>3} at {r['home_team']:<3}  model: {r['home_team']} {-r['model_margin']:+.1f}, total {r['model_total']:.1f}"
                + (f"   | market: {r['home_team']} {-sp:+.1f}, total {r['total_line']:.1f}" if sp is not None else ""))
    log(f"done in {time.time() - t0:.0f}s -> data/strength/")


if __name__ == "__main__":
    main()
