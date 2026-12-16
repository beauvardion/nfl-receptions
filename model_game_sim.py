# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 3: GAME SIMULATOR (possessions, plays, game script)
#
#  WHAT IT DOES
#    Simulates every game drive by drive, for both teams together, thousands of
#    times. Out come full DISTRIBUTIONS (not single numbers) of each team's
#    drives, plays and dropbacks, the score path that drives play-calling, and
#    overtime. Later phases (targets, catches) are computed on top of these
#    simulated games.
#
#    1. Drive table: every real drive since 2016 (result, plays, dropbacks, clock
#       used, start field position, score margin, time left).
#    2. Drive-result model: a regularised multinomial logistic regression
#       (Bayesian MAP with a Gaussian prior), refitted each season on earlier
#       seasons only.
#    3. Drive length: plays, dropbacks and clock are drawn TOGETHER from real
#       drives in the same situation (conditional empirical resampling), so the
#       real, lumpy shapes (three-and-outs, two-minute drills, clock-killing
#       drives) are kept instead of smoothed away.
#    4. Market calibration: each team's scoring strength is solved so the
#       simulated average points equal the market's implied team total
#       (spread + total), using common random numbers.
#    5. Game-level random effects (correlated between the two teams) so the
#       spread of simulated scores matches the real spread of results around
#       the market - fitted by the method of moments.
#    6. Validation, forward-chained (each season predicted with models fitted
#       only on earlier data): plays vs Poisson/normal/negative-binomial
#       baselines with proper scoring rules, PIT, interval coverage, overtime
#       rate, margin key numbers, spread/total calibration.
#
#  RUN (after build_features.py)
#    .venv\Scripts\python.exe model_game_sim.py              full history + upcoming games
#    .venv\Scripts\python.exe model_game_sim.py --upcoming   only the upcoming games (weekly)
#    .venv\Scripts\python.exe model_game_sim.py --leakage-test 2025-9   point-in-time check
#    options: --sims N (simulations per game), --seasons 2022-2026
#    Settings are in data/sim/sim_params.json (tuned values, see DEFAULT_PRM below).
#
#  OUTPUT (data/sim/)
#    drives.parquet               the real drive table
#    team_game_sims.parquet       per team-game: plays/dropbacks/drives/points summaries,
#                                 plays and dropbacks distributions (PMF), P(overtime)
#    sims_<season>.npz            stored simulations per team-game (for later phases)
#  --targets model: the same simulation scaled to the model's OWN expected points (Phase 9,
#    model_team_strength.py) instead of the market's, written to data/sim_model/. Used only by the
#    simulator's Spreads & totals page; the receptions model keeps the market version (Phase 9 test).
#    sim_params.json              tuned settings
#    validation_report.txt        every check from the last run
# =============================================================================

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
FEAT = HERE / "data" / "features"
OUT = HERE / "data" / "sim"
TARGETS = "market"        # "model": scale scoring to Phase 9's own expected points (data/strength/), not the market's


def read_team_games():
    """team_games.parquet; with TARGETS = "model" the market's implied team total is replaced by the model's own
    expected points (Phase 9, model_team_strength.py) wherever the model has a forecast (2018 on)."""
    tg = pl.read_parquet(FEAT / "team_games.parquet")
    if TARGETS != "model":
        return tg
    ms = pl.read_parquet(HERE / "data" / "strength" / "team_game_strength.parquet").select(
        "game_id", "team", pl.col("model_pts").fill_nan(None))           # no model forecast (before 2018): market
    return tg.join(ms, on=["game_id", "team"], how="left").with_columns(
        pl.coalesce("model_pts", "implied_team_total").alias("implied_team_total")).drop("model_pts")
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
FIRST_SEASON = 2016
FIRST_SIM_SEASON = 2017          # needs one earlier season to learn from

# drive results the simulator knows about
RESULTS = ["TD", "FG", "MISS_FG", "PUNT", "TURNOVER", "OPP_TD", "SAFETY", "END_HALF"]
R = {r: i for i, r in enumerate(RESULTS)}
RESULT_MAP = {"Touchdown": "TD", "Field goal": "FG", "Missed field goal": "MISS_FG", "Punt": "PUNT",
              "Turnover": "TURNOVER", "Turnover on downs": "TURNOVER", "Opp touchdown": "OPP_TD",
              "Safety": "SAFETY", "End of half": "END_HALF"}

# situations ("regimes") with different play-calling and clock behaviour
REGIMES = ["normal", "late_lead", "late_trail", "two_min", "two_min_lead"]
# script buckets stored for later phases: offense margin at drive start x game phase
MARGIN_EDGES = [-8.5, -0.5, 0.5, 8.5]           # <=-9 | -8..-1 | 0 | 1..8 | >=9
PHASES = ["early", "late", "two_min"]
N_BUCKETS = (len(MARGIN_EDGES) + 1) * len(PHASES)

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def fix_team(c):
    return pl.col(c).replace(FRANCHISE)


# ============================================================================ 1. drive table
PBP_COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "qb_kneel",
            "qb_spike", "two_point_attempt", "qb_dropback", "game_seconds_remaining", "half_seconds_remaining",
            "game_half", "yardline_100", "score_differential", "posteam_score", "defteam_score",
            "posteam_score_post", "defteam_score_post", "fixed_drive", "fixed_drive_result",
            "extra_point_result", "two_point_conv_result"]


def regime_expr(margin, half, hs):
    """Situation at drive start. Q4 = second half with <= 15:00 left."""
    two = hs <= 120
    late = (half == "Half2") & (hs <= 900)
    return (pl.when(two & (half == "Half2") & (margin > 0)).then(pl.lit("two_min_lead"))
            .when(two).then(pl.lit("two_min"))
            .when(late & (margin > 0)).then(pl.lit("late_lead"))
            .when(late & (margin < 0)).then(pl.lit("late_trail"))
            .otherwise(pl.lit("normal")))


def clock_phase_np(hs):
    """Time left in the period: 0 = more than 6:00, 1 = 2:00-6:00, 2 = 1:00-2:00,
    3 = 0:30-1:00, 4 = under 0:30. Drive length depends strongly on it (two-minute warning,
    timeouts, hurry-up, kneel-downs), so drive length is sampled from drives that started with
    similar time left."""
    hs = np.asarray(hs, dtype=float)
    return np.select([hs > 360, hs > 120, hs > 60, hs > 30], [0, 1, 2, 3], 4)


N_CP = 5


def fp_bucket_np(yl):
    """Start field position bucket from yards to the end zone."""
    return np.digitize(yl, [50.5, 65.5, 80.5])        # 0: opp half, 1: 51-65, 2: 66-80, 3: own 20 or worse


def build_drives():
    seasons = [s for s in range(FIRST_SEASON, 2100) if (NFLV / "pbp" / f"pbp_{s}.parquet").exists()]
    p = pl.concat([pl.read_parquet(NFLV / "pbp" / f"pbp_{s}.parquet", columns=PBP_COLS) for s in seasons],
                  how="diagonal_relaxed")
    p = p.with_columns(fix_team("posteam"), fix_team("defteam"), pl.col("season").cast(pl.Int32),
                       pl.col("week").cast(pl.Int32)).filter(pl.col("posteam").is_not_null()
                                                             & pl.col("fixed_drive").is_not_null())
    p = p.sort("game_id", "play_id")
    scrim = (pl.col("play_type").is_in(["pass", "run"]) & (pl.col("qb_kneel").fill_null(0) == 0)
             & (pl.col("qb_spike").fill_null(0) == 0) & (pl.col("two_point_attempt").fill_null(0) == 0))
    # A drive is (game, drive number, team in possession): nflverse occasionally files a few
    # plays of the other team under the same drive number (e.g. the extra point after a
    # defensive touchdown), so splitting by possession keeps every play with the right team.
    d = p.group_by("game_id", "fixed_drive", "posteam", maintain_order=True).agg(
        pl.col("season").first(), pl.col("week").first(), pl.col("season_type").first(),
        pl.col("posteam").first().alias("offense"), pl.col("defteam").first().alias("defense"),
        pl.col("game_half").first().alias("half"),
        pl.col("game_seconds_remaining").first().alias("t_start"),
        pl.col("half_seconds_remaining").first().alias("hs_start"),
        pl.col("score_differential").first().alias("margin"),
        pl.col("yardline_100").filter(scrim).first().alias("fp_scrim"),
        pl.col("yardline_100").drop_nulls().first().alias("fp_any"),
        scrim.sum().alias("plays"),
        (scrim & (pl.col("qb_dropback") == 1)).sum().alias("dropbacks"),
        pl.col("fixed_drive_result").first().alias("result_raw"),
        (pl.col("posteam_score_post").max() - pl.col("posteam_score").first()).alias("off_pts"),
        (pl.col("defteam_score_post").max() - pl.col("defteam_score").first()).alias("def_pts"),
        pl.col("extra_point_result").is_not_null().sum().alias("xp_att"),
        (pl.col("extra_point_result") == "good").sum().alias("xp_good"),
        pl.col("two_point_conv_result").is_not_null().sum().alias("tp_att"),
        (pl.col("two_point_conv_result") == "success").sum().alias("tp_good"),
    )
    d = d.with_columns(pl.coalesce("fp_scrim", "fp_any").alias("fp"),
                       pl.col("result_raw").replace_strict(RESULT_MAP, default=None).alias("result"))
    # keep the main possession of each drive number, plus any split-off piece with real plays
    d = d.with_columns(pl.col("plays").rank("ordinal", descending=True).over("game_id", "fixed_drive").alias("_rk"))
    d = d.filter((pl.col("_rk") == 1) | (pl.col("plays") > 0)).drop("_rk", "posteam")
    # clock used = time until the next drive starts (same half); last drive of a half runs to its end
    d = d.sort("game_id", "fixed_drive", pl.col("t_start"), descending=[False, False, True]).with_columns(
        pl.col("t_start").shift(-1).over("game_id", "half").alias("t_next"))
    half_end = (pl.when(pl.col("half") == "Half1").then(1800.0).otherwise(0.0))
    d = d.with_columns(
        pl.when(pl.col("half") == "Overtime").then(pl.col("hs_start") - pl.col("hs_start").shift(-1).over("game_id", "half"))
        .otherwise(pl.col("t_start") - pl.coalesce("t_next", half_end)).alias("duration"))
    d = d.with_columns(pl.col("duration").clip(0, 1800).fill_null(0),
                       regime_expr(pl.col("margin"), pl.col("half"), pl.col("hs_start")).alias("regime"))
    d = d.filter(pl.col("result").is_not_null() & pl.col("fp").is_not_null() & pl.col("margin").is_not_null()
                 & pl.col("hs_start").is_not_null())
    # clock values over 15 minutes for one drive are data errors (e.g. weather delays)
    d = d.with_columns((pl.col("duration") <= 900).alias("clock_ok"))
    games = pl.read_parquet(FEAT / "games.parquet").select("game_id", "gameday")
    d = d.join(games, on="game_id", how="left")
    return d.drop("fp_scrim", "fp_any", "t_next")


# ============================================================================ 2. drive-result model
HALF_CODE = {"Half1": 0, "Half2": 1, "Overtime": 2}
FEATURES = ["intercept", "fp", "fp_gt20", "fp_gt40", "fp_gt60", "fp_gt80", "late_lead", "late_trail", "two_min",
            "two_min_lead", "margin", "margin_late", "two_min_clock", "last_40s", "clock_5min", "strength", "strength_fp",
            "overtime",
            # endgame: what a team needs changes behaviour sharply (kick to tie, need a TD, kneel)
            "late_m_le17", "late_m_9_16", "late_m_4_8", "late_m_1_3", "late_m_0", "late_p_1_3", "late_p_4_8",
            "two_m_9_16", "two_m_4_8", "two_m_1_3", "two_m_0", "two_p_1_3", "ot_tied",
            # final five minutes of the game: four-down territory, playing for the field goal
            "end5_m_9_16", "end5_m_4_8", "end5_m_1_3", "end5_0", "end5_p_1_3", "end5_p_4_8", "end5_p_9"]


def regime_np(margin, half_code, hs):
    """Same rule as regime_expr, for numpy arrays: returns an index into REGIMES."""
    two = hs <= 120
    late = (half_code >= 1) & (hs <= 900)
    reg = np.zeros(len(hs), dtype=np.int8)
    reg[late & (margin > 0)] = 1
    reg[late & (margin < 0)] = 2
    reg[two] = 3
    reg[two & (half_code >= 1) & (margin > 0)] = 4
    return reg


def design(fp, margin, hs, half_code, strength):
    """Drive-start situation -> feature matrix. Field position enters as a piecewise-linear
    spline (knots every 20 yards) so the curve can bend where it needs to (field-goal range,
    backed-up drives) without assuming a shape."""
    n = len(fp)
    f = fp / 100.0
    reg = regime_np(margin, half_code, hs)
    m = np.clip(margin, -30, 30) / 10.0
    late = (reg == 1) | (reg == 2)
    two = (reg == 3) | (reg == 4)
    e5 = (half_code == 1) & (hs <= 300)
    X = np.column_stack([
        np.ones(n), f, np.maximum(fp - 20, 0) / 100, np.maximum(fp - 40, 0) / 100,
        np.maximum(fp - 60, 0) / 100, np.maximum(fp - 80, 0) / 100,
        reg == 1, reg == 2, reg == 3, reg == 4,
        m, m * late, np.where(two, hs / 120.0, 0.0), (hs <= 40) & two, np.maximum(300 - hs, 0) / 300,
        strength, strength * f, half_code == 2,
        late & (margin <= -17), late & (margin >= -16) & (margin <= -9), late & (margin >= -8) & (margin <= -4),
        late & (margin >= -3) & (margin <= -1), late & (margin == 0), late & (margin >= 1) & (margin <= 3),
        late & (margin >= 4) & (margin <= 8),
        two & (half_code >= 1) & (margin >= -16) & (margin <= -9), two & (half_code >= 1) & (margin >= -8) & (margin <= -4),
        two & (half_code >= 1) & (margin >= -3) & (margin <= -1), two & (half_code >= 1) & (margin == 0),
        two & (half_code >= 1) & (margin >= 1) & (margin <= 3),
        (half_code == 2) & (margin == 0),
        e5 & (margin >= -16) & (margin <= -9), e5 & (margin >= -8) & (margin <= -4), e5 & (margin >= -3) & (margin <= -1),
        e5 & (margin == 0), e5 & (margin >= 1) & (margin <= 3), e5 & (margin >= 4) & (margin <= 8), e5 & (margin >= 9),
    ]).astype(np.float64)
    return X


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_multinomial(X, y, w=None, lam=1.0, iters=50):
    """Multinomial logistic regression with an L2 penalty: the MAP estimate of a Bayesian
    model with a Gaussian prior N(0, 1/lam) on every coefficient except the intercepts.
    Solved by Newton's method with a backtracking line search (each step is halved until
    the penalised log-likelihood improves), which guarantees convergence.
    Class 0 is the reference (its coefficients are fixed at 0), so the fit is identified."""
    n, P = X.shape
    K = len(RESULTS)
    w = np.ones(n) if w is None else w
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1
    pen = np.full(P, lam)
    pen[0] = 1e-4
    free = K - 1

    def objective(Bf):
        Z = X @ Bf
        Z = Z - Z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(Z).sum(axis=1))
        ll = np.sum(w * (Z[np.arange(n), y] - lse))
        return -ll + 0.5 * np.sum(pen[:, None] * Bf[:, 1:] ** 2)

    B = np.zeros((P, K))
    # start from the class base rates (intercepts only)
    freq = np.bincount(y, weights=w, minlength=K) + 0.5
    B[0, 1:] = np.log(freq[1:] / freq[0])
    f_old = objective(B)
    for _ in range(iters):
        Pm = softmax(X @ B)
        G = (X.T @ (w[:, None] * (Pm - Y)))[:, 1:] + pen[:, None] * B[:, 1:]
        H = np.zeros((P * free, P * free))
        for a in range(free):
            for b in range(a, free):
                pa, pb = Pm[:, a + 1], Pm[:, b + 1]
                c = w * pa * ((a == b) - pb)
                blk = X.T @ (X * c[:, None])
                if a == b:
                    blk[np.diag_indices(P)] += pen
                H[a * P:(a + 1) * P, b * P:(b + 1) * P] = blk
                H[b * P:(b + 1) * P, a * P:(a + 1) * P] = blk.T
        step = np.linalg.solve(H + 1e-6 * np.eye(P * free), G.T.reshape(-1)).reshape(free, P).T
        t = 1.0
        while True:
            Bn = B.copy()
            Bn[:, 1:] -= t * step
            f_new = objective(Bn)
            if f_new <= f_old or t < 1e-4:
                break
            t /= 2
        B, done = Bn, (f_old - f_new) < 1e-7 * max(1.0, abs(f_old))
        f_old = f_new
        if done:
            break
    return B


def drive_design(d):
    return design(d["fp"].to_numpy().astype(float), d["margin"].to_numpy().astype(float),
                  d["hs_start"].to_numpy().astype(float),
                  d["half"].replace_strict(HALF_CODE).to_numpy(), d["strength"].to_numpy().astype(float))


def add_strength(d):
    """Offense strength used in training = log of the market-implied team total (closing),
    relative to 22.5 points. In simulation this slot is solved per game (section 4)."""
    tg = read_team_games().select("game_id", pl.col("team").alias("offense"),
                                                              "implied_team_total")
    d = d.join(tg, on=["game_id", "offense"], how="left")
    return d.with_columns((pl.col("implied_team_total").fill_null(22.5).clip(8, 45) / 22.5).log().alias("strength"))


def fit_result_models(d, seasons, lam):
    """One model per season, trained on up to three earlier seasons."""
    models = {}
    for s in seasons:
        tr = d.filter(pl.col("season").is_between(max(FIRST_SEASON, s - 3), s - 1))
        if tr.height == 0:
            continue
        X = drive_design(tr)
        y = tr["result"].replace_strict(R).to_numpy()
        models[s] = fit_multinomial(X, y, lam=lam)
    return models


# ============================================================================ 3. resampling pools
MIN_STRATUM = 25          # fewer real drives than this in a situation -> borrow from a broader one


class Pools:
    """Real drives available before a given date, organised for fast random sampling.
    Drive length (plays, dropbacks, clock) is drawn as ONE real drive from the same situation
    (score regime x half x time left x field position x result), so the joint shape - e.g. the
    spike of 3-play punts, quick two-minute scores, long clock-killing drives - is kept
    exactly. Recent drives are weighted more (half-life in weeks). Sparse situations back off
    to broader ones, giving up field position first and time left last."""

    def __init__(self, d, season, cutoff, half_life_weeks=16.0):
        win = d.filter(pl.col("season").is_between(season - 2, season) & (pl.col("gameday") < cutoff))
        ok = win.filter(pl.col("clock_ok"))
        # recency weight: a drive h weeks (calendar) before the cutoff counts 0.5**(h / half-life)
        age_wk = ((pl.lit(cutoff).str.to_date() - pl.col("gameday").str.to_date()).dt.total_days() / 7.0)
        wts = ok.select((0.5 ** (age_wk / half_life_weeks)).alias("w"))["w"].to_numpy() if half_life_weeks else np.ones(ok.height)
        reg = ok["regime"].replace_strict({r: i for i, r in enumerate(REGIMES)}).to_numpy()
        cp = clock_phase_np(ok["hs_start"].to_numpy().astype(float))
        h2 = (ok["half"].to_numpy() != "Half1").astype(np.int64)
        rc = (reg * 2 + h2) * N_CP + cp                       # regime x half x clock phase
        fpb = fp_bucket_np(ok["fp"].to_numpy())
        res = ok["result"].replace_strict(R).to_numpy()
        nR, nF, nK = len(REGIMES) * 2 * N_CP, 4, len(RESULTS)
        key = (rc * nF + fpb) * nK + res
        order = np.argsort(key, kind="stable")
        self.plays = ok["plays"].to_numpy()[order].astype(np.int16)
        self.dropbacks = ok["dropbacks"].to_numpy()[order].astype(np.int16)
        self.duration = ok["duration"].to_numpy()[order].astype(np.float64)
        self.hs = np.maximum(ok["hs_start"].to_numpy()[order].astype(np.float64), 1.0)
        self.w = wts[order]
        ks = key[order]
        n_keys = nR * nF * nK
        start = np.searchsorted(ks, np.arange(n_keys))
        count = np.searchsorted(ks, np.arange(n_keys), side="right") - start
        # Back-off for sparse strata. Detail is given up in order of how little it matters for
        # drive LENGTH: field position first, then the score regime, then the half - time left
        # in the period is kept until the very last level (it matters most).
        self.start, self.count = start.copy(), count.copy()
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        reg_s, h2_s, cp_s, res_s = reg, h2, cp, res
        levels = [lambda r_, h_, c_, k: (reg_s == r_) & (h2_s == h_) & (cp_s == c_) & (res_s == k),
                  lambda r_, h_, c_, k: (h2_s == h_) & (cp_s == c_) & (res_s == k),
                  lambda r_, h_, c_, k: (cp_s == c_) & (res_s == k),
                  lambda r_, h_, c_, k: (res_s == k)]
        cache = {}
        extra_p, extra_d, extra_t, extra_w, extra_h = [], [], [], [], []
        base = len(self.plays)
        for r_ in range(len(REGIMES)):
            for h_ in range(2):
                for c_ in range(N_CP):
                    for f in range(nF):
                        for k in range(nK):
                            kk = ((((r_ * 2 + h_) * N_CP + c_) * nF + f) * nK + k)
                            if count[kk] >= MIN_STRATUM:
                                continue
                            pos = None
                            for li, lev in enumerate(levels):
                                ck = (li, r_ if li == 0 else -1, h_ if li <= 1 else -1, c_ if li <= 2 else -1, k)
                                if ck not in cache:
                                    cache[ck] = np.sort(inv[np.flatnonzero(lev(r_, h_, c_, k))])
                                if len(cache[ck]) >= MIN_STRATUM:
                                    pos = cache[ck]
                                    break
                            if pos is None:
                                pos = cache[ck] if len(cache[ck]) else np.arange(len(order))
                            extra_p.append(self.plays[pos]); extra_d.append(self.dropbacks[pos])
                            extra_t.append(self.duration[pos]); extra_w.append(self.w[pos]); extra_h.append(self.hs[pos])
                            self.start[kk], self.count[kk] = base, len(pos)
                            base += len(pos)
        if extra_p:
            self.plays = np.concatenate([self.plays] + extra_p)
            self.dropbacks = np.concatenate([self.dropbacks] + extra_d)
            self.duration = np.concatenate([self.duration] + extra_t)
            self.w = np.concatenate([self.w] + extra_w)
            self.hs = np.concatenate([self.hs] + extra_h)
        self.cw = np.cumsum(self.w)                       # global cumulative weights (monotone)
        self.cw0 = self.cw - self.w                       # cumulative weight before each row
        # next drive's starting field position (for the team that gets the ball)
        w2 = win.sort("game_id", "fixed_drive").with_columns(
            pl.col("fp").shift(-1).over("game_id", "half").alias("next_fp"),
            pl.col("offense").shift(-1).over("game_id", "half").alias("next_off"))
        w2 = w2.filter(pl.col("next_fp").is_not_null())
        turnover_like = w2.filter(pl.col("result").is_in(["PUNT", "TURNOVER", "MISS_FG"]) & (pl.col("next_off") != pl.col("offense")))
        tl_res = turnover_like["result"].replace_strict(R).to_numpy()
        tl_fpb = fp_bucket_np(turnover_like["fp"].to_numpy())
        nfp = turnover_like["next_fp"].to_numpy().astype(np.float64)
        self.next_fp = {}
        for k in (R["PUNT"], R["TURNOVER"], R["MISS_FG"]):
            for f in range(nF):
                v = nfp[(tl_res == k) & (tl_fpb == f)]
                if len(v) < MIN_STRATUM:
                    v = nfp[tl_res == k]
                self.next_fp[(k, f)] = v
        # kickoffs: kickoff rules changed in 2024 and 2025, so use this season's kickoffs once
        # there are enough of them, else last season's
        kick = d.filter(pl.col("gameday") < cutoff).sort("game_id", "fixed_drive").with_columns(
            pl.col("result").shift(1).over("game_id", "half").alias("prev_result"),
            pl.int_range(pl.len()).over("game_id", "half").alias("k_in_half"))
        kick = kick.filter(pl.col("prev_result").is_in(["TD", "FG", "OPP_TD"]) | (pl.col("k_in_half") == 0))
        cur = kick.filter(pl.col("season") == season)
        src = cur if cur.height >= 150 else kick.filter(pl.col("season") == season - 1)
        if src.height < 150:
            src = kick.filter(pl.col("season") <= season).tail(3000)
        self.kick_fp = src["fp"].to_numpy().astype(np.float64)
        saf = d.filter(pl.col("gameday") < cutoff).sort("game_id", "fixed_drive").with_columns(
            pl.col("result").shift(1).over("game_id", "half").alias("prev_result")).filter(pl.col("prev_result") == "SAFETY")
        self.safety_fp = saf["fp"].to_numpy().astype(np.float64) if saf.height >= 10 else np.array([60.0])
        # after a touchdown: kick success, two-point success, and how often teams go for two
        # outside the late-game chart situations
        td = win.filter(pl.col("result") == "TD")
        xa, xg, ta, tg_ = (float(td[c].sum()) for c in ("xp_att", "xp_good", "tp_att", "tp_good"))
        self.p_kick = (xg + 9) / (xa + 10)
        self.p_two = (tg_ + 5) / (ta + 10)
        early = td.filter(~((pl.col("half") == "Half2") & (pl.col("hs_start") <= 900)))
        ea, et = float(early["xp_att"].sum()), float(early["tp_att"].sum())
        self.go2_rate = (et + 1) / (ea + et + 20)
        # hurry-up: seconds per play inside the final 2:00 vs normal (about 0.4)
        nz = ok.filter(~pl.col("result").is_in(["END_HALF"]) & (pl.col("plays") > 0))
        spp = {r_: (lambda y: y["duration"].sum() / max(y["plays"].sum(), 1))(nz.filter(pl.col("regime") == r_))
               for r_ in ("normal", "two_min")}
        self.hurry_ratio = float(np.clip(spp["two_min"] / spp["normal"], 0.2, 1.0))
        self.n_drives = ok.height

    def sample_drive(self, key, u):
        """Weighted draw of one real drive from the situation's stratum: a point u in (0,1) is
        mapped onto the stratum's slice of the cumulative recency weights (inverse-CDF sampling)."""
        lo = self.cw0[self.start[key]]
        hi = self.cw[self.start[key] + self.count[key] - 1]
        idx = np.searchsorted(self.cw, lo + u * (hi - lo), side="right")
        idx = np.clip(idx, self.start[key], self.start[key] + self.count[key] - 1)
        return self.plays[idx], self.dropbacks[idx], self.duration[idx], self.hs[idx]

    def sample_from(self, arr, u):
        return arr[np.minimum((u * len(arr)).astype(np.int64), len(arr) - 1)]


# ============================================================================ 4. the game simulator
def ot_rules(season, game_type):
    """Overtime rules by era. Returns (period seconds, both teams guaranteed a possession,
    ties allowed). Regular season: 15-min modified sudden death until 2016, 10 min from 2017,
    both teams possess from 2025. Playoffs: 15-min periods, both teams possess from 2022."""
    post = game_type != "REG"
    if post:
        return 900.0, season >= 2022, False
    return (900.0 if season <= 2016 else 600.0), season >= 2025, True


def bucket_index(margin, half, t):
    mb = np.digitize(margin, MARGIN_EDGES)
    phase = np.where((half <= 1) & (t <= 120), 2, np.where((half == 2) | ((half == 1) & (t <= 900)), 1, 0))
    return phase * (len(MARGIN_EDGES) + 1) + mb


def simulate(G, pools, B, theta, pace, S, seed, keep_buckets=False, max_steps=80, capture=None, diag=None,
             capture_at=(1, 300)):
    """Simulate every game in G (dict of per-game numpy arrays) S times.
    theta: (n_games, 2) offense strength for [home, away] (already including random effects
    if they are wanted: shape (n_games*S, 2) also accepted). pace: same shapes, clock multiplier
    for normal-regime drives. Returns a dict of per-path arrays, path = game index * S + sim."""
    rng = np.random.default_rng(seed)
    ng = len(G["season"])
    N = ng * S
    gi = np.repeat(np.arange(ng), S)
    th = theta if theta.shape[0] == N else np.repeat(theta, S, axis=0)
    pc = pace if pace.shape[0] == N else np.repeat(pace, S, axis=0)
    ot_len = np.array([ot_rules(s, t)[0] for s, t in zip(G["season"], G["game_type"])])[gi]
    ot_both = np.array([ot_rules(s, t)[1] for s, t in zip(G["season"], G["game_type"])])[gi]
    ot_tie = np.array([ot_rules(s, t)[2] for s, t in zip(G["season"], G["game_type"])])[gi]

    score = np.zeros((N, 2), dtype=np.int16)
    plays = np.zeros((N, 2), dtype=np.int16)
    drops = np.zeros((N, 2), dtype=np.int16)
    drives = np.zeros((N, 2), dtype=np.int16)
    nb = N_BUCKETS
    bplays = np.zeros((N, 2, nb), dtype=np.int16) if keep_buckets else None
    bdrops = np.zeros((N, 2, nb), dtype=np.int16) if keep_buckets else None
    recv = (rng.random(N) < 0.5).astype(np.int8)           # who receives the opening kickoff
    poss = recv.copy()
    half = np.zeros(N, dtype=np.int8)
    t = np.full(N, 1800.0)
    fp = pools.sample_from(pools.kick_fp, rng.random(N))
    done = np.zeros(N, dtype=bool)
    ot_pos = np.zeros((N, 2), dtype=np.int8)               # possessions each team has had in OT
    went_ot = np.zeros(N, dtype=bool)
    nK = len(RESULTS)
    cap_done = np.zeros(N, dtype=bool)
    for _ in range(max_steps):
        A = np.flatnonzero(~done)
        if len(A) == 0:
            break
        # draw for EVERY path every step (even finished ones) so path k always gets the same
        # random numbers whatever happens to other paths: true common random numbers
        U = rng.random((N, 8))
        u = U[A, :5]
        o = poss[A]
        sc_o = score[A, o].astype(np.float64)
        sc_d = score[A, 1 - o].astype(np.float64)
        margin = sc_o - sc_d
        hA, tA, fA = half[A], t[A], fp[A]
        if capture is not None:
            first5 = (hA == capture_at[0]) & (tA <= capture_at[1]) & ~cap_done[A]
            capture[A[first5]] = (score[A[first5], 0] - score[A[first5], 1])
            cap_done[A[first5]] = True
        X = design(fA, margin, tA, hA, th[A, o])
        Pm = softmax(X @ B)
        res = (u[:, 0:1] > np.cumsum(Pm, axis=1)[:, :-1]).sum(axis=1)
        reg = regime_np(margin, hA, tA)
        key = (((reg.astype(np.int64) * 2 + (hA >= 1)) * N_CP + clock_phase_np(tA)) * 4 + fp_bucket_np(fA)) * nK + res
        npl, ndb, dur, hs_src = pools.sample_drive(key, u[:, 1])
        cpA = clock_phase_np(tA)
        dur = np.where(reg == 0, dur * pc[A, o], dur)
        # two-minute warning: the part of a drive that runs past 2:00 is played at hurry-up pace,
        # except by a team leading late in the game (it runs the clock out)
        # (drives starting 2:00-6:00 out were drawn from real drives that already include this)
        cross = (tA > 360) & (tA - dur < 120) & ~((hA >= 1) & (margin > 0))
        dur = np.where(cross, (tA - 120) + (120 - (tA - dur)) * pools.hurry_ratio, dur)
        # clock runs out mid-drive: keep the plays run so far; a non-scoring drive ends the period
        short = dur > tA
        frac = np.where(short, tA / np.maximum(dur, 1e-9), 1.0)
        npl = np.floor(npl * frac + u[:, 2]).astype(np.int16)
        ndb = np.minimum(np.floor(ndb * frac + u[:, 2]).astype(np.int16), npl)
        dur = np.minimum(dur, tA)
        scoring = (res == R["TD"]) | (res == R["FG"]) | (res == R["OPP_TD"]) | (res == R["SAFETY"])
        res = np.where(short & ~scoring, R["END_HALF"], res)
        # a period only ends when its clock reaches zero: an "end of half" drive drawn with time
        # still left becomes an ordinary change of possession (time must always add up to 60:00)
        res = np.where((res == R["END_HALF"]) & (tA - dur > 0.5), R["PUNT"], res)
        if diag is not None and "path_cp" in diag:
            np.add.at(diag["path_cp"], (A, hA, cpA), npl)
        if diag is not None:
            for c in range(N_CP):
                mk = (cpA == c) & (hA <= 1)
                diag.setdefault("drives", np.zeros(N_CP))[c] += mk.sum()
                diag.setdefault("plays", np.zeros(N_CP))[c] += npl[mk].sum()
                diag.setdefault("short", np.zeros(N_CP))[c] += (short & mk).sum()
            diag["paths"] = N
        plays[A, o] += npl
        drops[A, o] += ndb
        drives[A, o] += 1
        if keep_buckets:
            b = bucket_index(margin, hA, tA)
            np.add.at(bplays, (A, o, b), npl)
            np.add.at(bdrops, (A, o, b), ndb)
        # points. After a touchdown: in the 4th quarter / overtime teams follow the two-point chart
        # (go for two when that leaves them down 2, 5, 9, 10, 12, 13, 16 or up 1, 5, 12);
        # earlier they go for two at the league rate. Margin after the 6 is from the scorer's side.
        scorer_m = np.where(res == R["OPP_TD"], -margin, margin) + 6
        late_td = ((hA == 1) & (tA - dur <= 900)) | (hA == 2)
        chart = np.isin(scorer_m, [-2, -5, -9, -10, -12, -13, -16, 1, 5, 12])
        go2 = np.where(late_td, chart, U[A, 5] < pools.go2_rate)
        made = u[:, 3] < np.where(go2, pools.p_two, pools.p_kick)
        tdp = 6 + np.where(made, np.where(go2, 2, 1), 0)
        add_o = np.where(res == R["TD"], tdp, np.where(res == R["FG"], 3, 0)).astype(np.int16)
        add_d = np.where(res == R["OPP_TD"], tdp, np.where(res == R["SAFETY"], 2, 0)).astype(np.int16)
        score[A, o] += add_o
        score[A, 1 - o] += add_d
        # next possession and field position
        u4 = u[:, 4]
        nfp = np.empty(len(A))
        kick = (res == R["TD"]) | (res == R["FG"]) | (res == R["OPP_TD"])
        nfp[kick] = pools.sample_from(pools.kick_fp, u4[kick])
        saf = res == R["SAFETY"]
        nfp[saf] = pools.sample_from(pools.safety_fp, u4[saf])
        fpb = fp_bucket_np(fA)
        for k in (R["PUNT"], R["TURNOVER"], R["MISS_FG"]):
            for f in range(4):
                m_ = (res == k) & (fpb == f)
                if m_.any():
                    nfp[m_] = pools.sample_from(pools.next_fp[(k, f)], u4[m_])
        endh = res == R["END_HALF"]
        nfp[endh] = 75.0
        new_poss = np.where(res == R["OPP_TD"], o, 1 - o).astype(np.int8)
        poss[A] = new_poss
        fp[A] = nfp
        t[A] = tA - dur
        # overtime bookkeeping
        in_ot = hA == 2
        if in_ot.any():
            Ao = A[in_ot]
            ot_pos[Ao, o[in_ot]] += 1
            first = ot_pos[Ao].sum(axis=1) == 1
            def_score = (res[in_ot] == R["OPP_TD"]) | (res[in_ot] == R["SAFETY"])
            td_first = first & (res[in_ot] == R["TD"]) & ~ot_both[Ao]
            both_had = (ot_pos[Ao] >= 1).all(axis=1)
            untied = score[Ao, 0] != score[Ao, 1]
            done[Ao[def_score | td_first | (both_had & untied)]] = True
        # end of period
        endp = np.flatnonzero((t[A] <= 0.5) | endh)
        if len(endp):
            E = A[endp]
            E = E[~done[E]]
            hE = half[E].copy()                               # periods as they were BEFORE this update
            h0 = E[hE == 0]
            half[h0] = 1; t[h0] = 1800.0; poss[h0] = 1 - recv[h0]
            fp[h0] = pools.sample_from(pools.kick_fp, U[h0, 5])
            h1 = E[hE == 1]
            tied = score[h1, 0] == score[h1, 1]
            fin = h1[~tied]
            done[fin] = True
            ot = h1[tied]
            half[ot] = 2; t[ot] = ot_len[ot]; went_ot[ot] = True
            poss[ot] = (U[ot, 6] < 0.5).astype(np.int8)
            fp[ot] = pools.sample_from(pools.kick_fp, U[ot, 7])
            h2 = E[hE == 2]
            done[h2[ot_tie[h2]]] = True                       # regular season: tie when OT clock expires
            again = h2[~ot_tie[h2]]                           # playoffs: another period
            t[again] = ot_len[again]
    return {"gi": gi, "score": score, "plays": plays, "dropbacks": drops, "drives": drives,
            "ot": went_ot, "bplays": bplays, "bdrops": bdrops}


def game_effects(ng, S, tau, rho, tau_pace, seed):
    """Game-level random effects, fixed per simulation path (common random numbers).
    Each team's scoring strength gets a shock tau * (sqrt(rho) * shared + sqrt(1-rho) * own):
    the shared part moves both teams together (weather, officiating, game flow), the own part
    separates them. Pace gets an independent log-normal shock per team."""
    rng = np.random.default_rng(seed + 7919)
    z_shared = rng.standard_normal((ng * S, 1))
    z_own = rng.standard_normal((ng * S, 2))
    eps = tau * (np.sqrt(rho) * z_shared + np.sqrt(1 - rho) * z_own)
    pace_eps = np.exp(tau_pace * rng.standard_normal((ng * S, 2)) - 0.5 * tau_pace ** 2)
    return eps, pace_eps


def calibrate_and_simulate(G, pools, B, target, pace, S, seed, prm, iters=8, tol=0.05, keep_buckets=False):
    """Solve each team's strength so the simulated mean points equal the market-implied team
    total. Secant method on log points (first step uses the typical slope, d log points /
    d strength = 0.75), with the SAME random numbers every iteration (common random numbers),
    so the only thing that changes between iterations is the strength. Stops when every team
    is within `tol` points of its target."""
    ng = len(G["season"])
    eps, pace_eps = game_effects(ng, S, prm["tau"], prm["rho"], prm["tau_pace"], seed)
    pace_path = np.repeat(pace, S, axis=0) * pace_eps
    tgt = np.clip(target, 5, 50)
    theta = np.log(tgt / 22.5)
    prev = None
    for it in range(iters):
        r = simulate(G, pools, B, np.repeat(theta, S, axis=0) + eps, pace_path, S, seed, keep_buckets=keep_buckets)
        mean_pts = r["score"].reshape(ng, S, 2).mean(axis=1).astype(np.float64)
        if np.abs(mean_pts - tgt).max() < tol:
            break
        gap = np.log(tgt) - np.log(np.maximum(mean_pts, 0.5))
        slope = np.full_like(theta, 0.75)
        if prev is not None:
            dth, dg = theta - prev[0], gap - prev[1]
            ok = np.abs(dth) > 1e-4
            slope = np.where(ok, np.clip(-dg / np.where(ok, dth, 1.0), 0.3, 2.0), 0.75)
        prev = (theta.copy(), gap.copy())
        theta = theta + gap / slope
    r["theta"] = theta
    r["mean_pts"] = mean_pts
    r["iters"] = it + 1
    return r


# ============================================================================ 5. run over history / upcoming
# Tuned on 2018-2021 (see the Code Guide); 2022+ is never used for tuning and is the held-out test.
#   lam        drive-result model penalty, by out-of-sample log loss (0.1-30 tried)
#   pool_hl    recency half-life (weeks) for resampled drives (8, 16, 32, none tried)
#   pace_alpha strength of the team pace adjustment (0, 0.5, 1, 1.5 tried; ranked probability score)
#   tau, rho   game-level random effects, by matching the real variance of margin and total
#   tau_pace   extra pace noise - not needed: simulated plays variance already matches
REFIT = "season"          # drive-outcome model: "season" (three previous seasons) or "week" (rolling window).
# Tested both on the same games (2018-2026): no difference beyond noise (held-out plays -0.9 SE,
# margin +0.8 SE, win-prob Brier +0.9 SE). The parts of this model that should follow the current
# season already do every week: the resampled drives (recency-weighted pools) and the strength
# solved from each game's market line. So the simpler once-per-season fit stays. Either way the
# weekly run and the backtest run the same code: the leakage test checks they match.
DEFAULT_PRM = {"lam": 0.3, "pool_hl": 16.0, "pace_alpha": 1.0, "tau": 0.14, "rho": 0.2, "tau_pace": 0.0}
PMF_MAX = 120
KEEP_SIMS = 500


def load_inputs():
    d = add_strength(build_drives())
    games = pl.read_parquet(FEAT / "games.parquet")
    tg = read_team_games()
    return d, games, tg


def week_groups(games, seasons, upcoming_only=False):
    """Games to simulate, grouped by (season, week). Upcoming = not yet played, with a market
    line, within 10 days of the last played game."""
    g = games.filter(pl.col("season").is_in(seasons) & pl.col("spread_line").is_not_null()
                     & pl.col("total_line").is_not_null())
    last = games.filter(pl.col("played"))["gameday"].max()
    horizon = (pl.lit(last).str.to_date() + pl.duration(days=10))
    up = g.filter(~pl.col("played") & (pl.col("gameday").str.to_date() <= horizon))
    g = up if upcoming_only else pl.concat([g.filter(pl.col("played")), up])
    return g.sort("gameday", "game_id").partition_by(["season", "week"], maintain_order=True)


def team_inputs(g, tg, alpha):
    """Market targets (implied team totals) and pace multipliers for [home, away]."""
    x = tg.filter(pl.col("game_id").is_in(g["game_id"].implode())).select(
        "game_id", "team", "is_home", "implied_team_total", "adj_secs_per_play_pred")
    h = g.select("game_id", "home_team", "away_team")
    h = h.join(x.rename({"team": "home_team", "implied_team_total": "it_h", "adj_secs_per_play_pred": "sp_h"}).drop("is_home"),
               on=["game_id", "home_team"], how="left")
    h = h.join(x.rename({"team": "away_team", "implied_team_total": "it_a", "adj_secs_per_play_pred": "sp_a"}).drop("is_home"),
               on=["game_id", "away_team"], how="left")
    tgt = np.column_stack([h["it_h"].to_numpy(), h["it_a"].to_numpy()]).astype(float)
    sp = np.column_stack([h["sp_h"].to_numpy(), h["sp_a"].to_numpy()]).astype(float)
    ref = np.nanmean(sp) if np.isfinite(sp).any() else 28.0
    sp = np.where(np.isfinite(sp), sp, ref)
    pace = (sp / ref) ** alpha
    return tgt, pace


PMF_BANDWIDTH = 1.5      # chosen on the tuning seasons (0.75-2.5 tried, by log score)


def pmf(x, top=PMF_MAX, h=PMF_BANDWIDTH):
    """Histogram of simulated counts, lightly smoothed with a discrete Gaussian kernel
    (bandwidth h). With a few thousand draws spread over ~60 values the raw histogram is
    ragged in the tails, and a forecast that gives an outcome near-zero probability by
    sampling luck is punished hard by the log score. Smoothing costs nothing in accuracy
    (ranked probability score unchanged) and fixes that."""
    p = np.bincount(np.clip(x, 0, top), minlength=top + 1) / len(x)
    if h <= 0:
        return p
    k = np.arange(-int(4 * h) - 1, int(4 * h) + 2)
    w = np.exp(-0.5 * (k / h) ** 2)
    p = np.convolve(p, w / w.sum(), mode="same")
    return p / p.sum()


def run(seasons, prm, S=4000, upcoming_only=False, keep_sims=True, quiet=False, refit=None):
    refit = refit or REFIT
    d, games, tg = load_inputs()
    groups = week_groups(games, seasons, upcoming_only)
    models, rows, store = {}, [], {}
    t0 = time.time()
    for g in groups:
        s, wk = int(g["season"][0]), int(g["week"][0])
        cutoff = g["gameday"].min()
        mk = (s, wk) if refit == "week" else s
        if mk not in models:
            models.clear()                     # only the current model is needed
            if refit == "week":
                # rolling window: every drive finished before this week, back exactly three seasons
                tr = d.filter((pl.col("gameday") < cutoff)
                              & (pl.col("season") * 100 + pl.col("week") >= (s - 3) * 100 + wk))
            else:
                tr = d.filter(pl.col("season").is_between(max(FIRST_SEASON, s - 3), s - 1))
            models[mk] = fit_multinomial(drive_design(tr), tr["result"].replace_strict(R).to_numpy(), lam=prm["lam"])
        B_ = models[mk]
        pools = Pools(d, s, cutoff, prm["pool_hl"])
        tgt, pace = team_inputs(g, tg, prm["pace_alpha"])
        ok = np.isfinite(tgt).all(axis=1)
        if not ok.all():
            g, tgt, pace = g.filter(pl.Series(ok)), tgt[ok], pace[ok]
        if g.height == 0:
            continue
        G = {"season": g["season"].to_numpy(), "game_type": g["game_type"].to_numpy()}
        r = calibrate_and_simulate(G, pools, B_, tgt, pace, S, seed=s * 1000 + wk, prm=prm, keep_buckets=keep_sims)
        ng = g.height
        sc = r["score"].reshape(ng, S, 2)
        plays = r["plays"].reshape(ng, S, 2)
        drops = r["dropbacks"].reshape(ng, S, 2)
        drv = r["drives"].reshape(ng, S, 2)
        ot = r["ot"].reshape(ng, S)
        for i in range(ng):
            for side, team, opp in ((0, g["home_team"][i], g["away_team"][i]), (1, g["away_team"][i], g["home_team"][i])):
                mine, theirs = sc[i, :, side].astype(int), sc[i, :, 1 - side].astype(int)
                rows.append({
                    "game_id": g["game_id"][i], "season": s, "week": wk, "team": team, "opponent": opp,
                    "is_home": side == 0, "played": bool(g["played"][i]), "target_pts": float(tgt[i, side]),
                    "sim_pts": float(mine.mean()), "sim_opp_pts": float(theirs.mean()),
                    "p_win": float(np.mean(mine > theirs) + 0.5 * np.mean(mine == theirs)),
                    "p_ot": float(ot[i].mean()), "strength": float(r["theta"][i, side]), "pace": float(pace[i, side]),
                    "margin_mean": float((mine - theirs).mean()), "margin_var": float((mine - theirs).var()),
                    "total_mean": float((mine + theirs).mean()), "total_var": float((mine + theirs).var()),
                    "pts_var": float(mine.var()),
                    "drives_mean": float(drv[i, :, side].mean()),
                    "plays_mean": float(plays[i, :, side].mean()), "plays_sd": float(plays[i, :, side].std()),
                    "dropbacks_mean": float(drops[i, :, side].mean()), "dropbacks_sd": float(drops[i, :, side].std()),
                    "plays_pmf": pmf(plays[i, :, side]).astype(np.float32).tolist(),
                    "dropbacks_pmf": pmf(drops[i, :, side]).astype(np.float32).tolist(),
                    "margin_pmf_offset": -60,
                    "margin_pmf": np.bincount(np.clip(mine - theirs + 60, 0, 120), minlength=121).astype(np.float32).tolist(),
                })
        if keep_sims:
            k = min(KEEP_SIMS, S)
            st = store.setdefault(s, {"game_id": [], "plays": [], "dropbacks": [], "score": [], "bplays": [], "bdrops": []})
            st["game_id"] += g["game_id"].to_list()
            st["plays"].append(plays[:, :k]); st["dropbacks"].append(drops[:, :k]); st["score"].append(sc[:, :k])
            st["bplays"].append(r["bplays"].reshape(ng, S, 2, N_BUCKETS)[:, :k].astype(np.int8))
            st["bdrops"].append(r["bdrops"].reshape(ng, S, 2, N_BUCKETS)[:, :k].astype(np.int8))
        if not quiet:
            print(f"\r  {s} week {wk:>2}: {ng} games  ({time.time() - t0:.0f}s)", end="", flush=True)
    if not quiet:
        print()
    out = pl.DataFrame(rows)
    for c in ("margin_pmf",):
        out = out.with_columns(pl.col(c).list.eval(pl.element() / pl.element().sum()))
    return out, store


# ============================================================================ 6. scoring distributions
def disc_normal(mean, sd, top=PMF_MAX):
    k = np.arange(top + 1)
    z = (k[None, :] - mean[:, None]) / sd[:, None]
    p = np.exp(-0.5 * z ** 2)
    return p / p.sum(axis=1, keepdims=True)


def poisson_pmf(mean, top=PMF_MAX):
    k = np.arange(top + 1)
    lg = np.cumsum(np.r_[0, np.log(np.arange(1, top + 1))])
    lp = k[None, :] * np.log(mean[:, None]) - mean[:, None] - lg[None, :]
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def negbin_pmf(mean, r, top=PMF_MAX):
    """Negative binomial with mean `mean` and size r (variance = mean + mean^2 / r)."""
    k = np.arange(top + 1)
    from math import lgamma
    lg_k = np.array([lgamma(x + 1) for x in k])
    rr = np.atleast_1d(r).astype(float)
    if rr.size == 1:
        rr = np.full(len(mean), rr[0])
    lgr = np.array([lgamma(x) for x in rr])
    lgkr = np.array([[lgamma(x + ri) for x in k] for ri in np.unique(rr)])
    idx = np.searchsorted(np.unique(rr), rr)
    lp = (lgkr[idx] - lgr[:, None] - lg_k[None, :] + rr[:, None] * np.log(rr[:, None] / (rr[:, None] + mean[:, None]))
          + k[None, :] * np.log(mean[:, None] / (rr[:, None] + mean[:, None])))
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def score_pmfs(P, y):
    """Proper scoring rules for count forecasts. P: (n, K) probabilities, y: outcomes.
    log score: mean log probability of what happened (higher is better).
    RPS: ranked probability score = sum over k of (F(k) - 1[y <= k])^2, i.e. the CRPS for
    counts; it rewards putting probability NEAR the outcome, not just on it (lower is better).
    PIT: randomised probability integral transform; uniform if the forecasts are calibrated."""
    n, K = P.shape
    y = np.clip(y.astype(int), 0, K - 1)
    P = 0.995 * P + 0.005 / K                      # floor: no outcome gets probability 0
    P = P / P.sum(axis=1, keepdims=True)
    F = np.cumsum(P, axis=1)
    logs = np.log(P[np.arange(n), y])
    ind = (np.arange(K)[None, :] >= y[:, None]).astype(float)
    rps = ((F - ind) ** 2).sum(axis=1)
    lo = np.where(y > 0, F[np.arange(n), np.maximum(y - 1, 0)], 0.0)
    hi = F[np.arange(n), y]
    pit = lo + np.random.default_rng(0).random(n) * (hi - lo)
    mean = (P * np.arange(K)).sum(axis=1)
    cover80 = np.mean((y >= np.argmax(F >= 0.1, axis=1)) & (y <= np.argmax(F >= 0.9, axis=1)))
    return {"log_score": float(logs.mean()), "rps": float(rps.mean()), "bias": float((mean - y).mean()),
            "mae": float(np.abs(mean - y).mean()), "cover80": float(cover80),
            "pit": np.histogram(pit, bins=10, range=(0, 1))[0] / n}


# ============================================================================ 7. validation
def fit_dispersion(resid, mean):
    """Negative-binomial size r by the method of moments: var = mean + mean^2 / r."""
    extra = np.mean(resid ** 2) - np.mean(mean)
    return float(np.clip(np.mean(mean ** 2) / max(extra, 1e-6), 1.0, 1e6))


def validate(out, tg, drives, tune_seasons=(2018, 2021)):
    log("\n== validation (each game simulated with models fitted only on earlier data) ==")
    log(f"   tuning seasons {tune_seasons[0]}-{tune_seasons[1]}; held-out = everything after (never used to choose anything)")
    act = tg.select("game_id", "team", "plays", "dropbacks", "points", "points_allowed", "adj_plays_pred",
                    "adj_dropbacks_pred", "overtime_played")
    j = out.filter(pl.col("played")).join(act, on=["game_id", "team"]).filter(
        pl.col("plays").is_not_null() & pl.col("adj_plays_pred").is_not_null())
    tune = j.filter(pl.col("season").is_between(*tune_seasons))
    for metric, mcol in (("plays", "adj_plays_pred"), ("dropbacks", "adj_dropbacks_pred")):
        log(f"\n-- {metric} per team-game: simulator vs smooth distributions --")
        # dispersion / sd for the baselines, fitted on the tuning seasons only
        r_ridge = fit_dispersion((tune[metric] - tune[mcol]).to_numpy(), tune[mcol].to_numpy())
        sd_ridge = float(np.std((tune[metric] - tune[mcol]).to_numpy()))
        r_sim = fit_dispersion((tune[metric] - tune[f"{metric}_mean"]).to_numpy(), tune[f"{metric}_mean"].to_numpy())
        sd_sim = float(np.std((tune[metric] - tune[f"{metric}_mean"]).to_numpy()))
        log(f"   (baselines fitted on tuning seasons: NB size {r_ridge:.0f} around ridge mean, {r_sim:.0f} around sim mean;"
            f" normal sd {sd_ridge:.2f} / {sd_sim:.2f})")
        for label, part in (("held-out", j.filter(pl.col("season") > tune_seasons[1])),
                            ("tuning", tune)):
            if part.height == 0:
                continue
            y = part[metric].to_numpy()
            mr = part[mcol].to_numpy().astype(float)
            ms = part[f"{metric}_mean"].to_numpy().astype(float)
            cands = {
                "SIMULATOR (full distribution)": np.array(part[f"{metric}_pmf"].to_list()),
                "same mean as sim, normal shape": disc_normal(ms, np.full(len(ms), sd_sim)),
                "same mean as sim, neg. binomial": negbin_pmf(ms, r_sim),
                "ridge mean, Poisson": poisson_pmf(mr),
                "ridge mean, neg. binomial": negbin_pmf(mr, r_ridge),
                "ridge mean, normal": disc_normal(mr, np.full(len(mr), sd_ridge)),
            }
            log(f"   {label} ({part.height:,} team-games)")
            log(f"     {'forecast':34s} {'log score':>9s} {'RPS':>7s} {'MAE':>6s} {'bias':>6s} {'80% cover':>9s}")
            for name, P in cands.items():
                sc = score_pmfs(P, y)
                log(f"     {name:34s} {sc['log_score']:9.4f} {sc['rps']:7.4f} {sc['mae']:6.3f} {sc['bias']:+6.2f} {sc['cover80']:9.3f}")
            sc = score_pmfs(cands["SIMULATOR (full distribution)"], y)
            log("     simulator PIT by decile (each should be ~0.100): " + " ".join(f"{v:.3f}" for v in sc["pit"]))
    # ---------------------------------------------------------------- scores
    h = out.filter(pl.col("played") & pl.col("is_home")).join(act, on=["game_id", "team"])
    am = (h["points"] - h["points_allowed"]).to_numpy()
    log("\n-- game scores --")
    for label, part_mask in (("held-out", h["season"].to_numpy() > tune_seasons[1]), ("all", np.ones(h.height, bool))):
        hh, amm = h.filter(pl.Series(part_mask)), am[part_mask]
        M = np.array(hh["margin_pmf"].to_list())
        tot = (hh["points"] + hh["points_allowed"]).to_numpy()
        log(f"   {label} ({hh.height:,} games): margin variance real {np.var(amm - hh['margin_mean'].to_numpy()):.1f} "
            f"sim {hh['margin_var'].mean():.1f} | total variance real {np.var(tot - hh['total_mean'].to_numpy()):.1f} "
            f"sim {hh['total_var'].mean():.1f} | overtime real {hh['overtime_played'].mean():.3f} sim {hh['p_ot'].mean():.3f}")
        line = "     final margin (either side)  " + "  ".join(
            f"{k}: {np.mean(np.abs(amm) == k):.3f}/{(M[:, 60 + k].mean() + (M[:, 60 - k].mean() if k else 0)):.3f}"
            for k in (0, 1, 2, 3, 4, 6, 7, 10, 14))
        log(line + "   (real/sim)")
        pw = hh["p_win"].to_numpy()
        won = (amm > 0) + 0.5 * (amm == 0)
        log(f"     home win probability: Brier {np.mean((pw - won) ** 2):.4f} (0.25 = coin flip); calibration by fifths: "
            + " ".join(f"{pw[b].mean():.2f}/{won[b].mean():.2f}" for b in np.array_split(np.argsort(pw), 5)))
    # ---------------------------------------------------------------- game-script buckets
    log("\n-- plays by game-script bucket (offense margin at drive start x phase), per team-game: real / sim --")
    log("   (later phases model pass rate per bucket, so the simulated time spent in each must be right)")
    return j


def bucket_check(store, drives, seasons):
    nb = len(MARGIN_EDGES) + 1
    names = [f"{ph}:{mb}" for ph in PHASES for mb in ["<=-9", "-8..-1", "0", "1..8", ">=9"]]
    d = drives.filter(pl.col("season").is_in(seasons) & (pl.col("half") != "Overtime"))
    b = bucket_index(d["margin"].to_numpy().astype(float), d["half"].replace_strict(HALF_CODE).to_numpy(),
                     d["hs_start"].to_numpy().astype(float))
    d = d.with_columns(pl.Series("b", b))
    sims = [np.concatenate(store[s]["bplays"]).astype(np.float32) for s in seasons if s in store]
    if not sims:
        return
    gids = [g for s in seasons if s in store for g in store[s]["game_id"]]
    d = d.filter(pl.col("game_id").is_in(gids))
    n = d["game_id"].n_unique() * 2
    act = np.bincount(d["b"].to_numpy(), weights=d["plays"].to_numpy().astype(float), minlength=N_BUCKETS) / n
    sim = np.concatenate(sims).mean(axis=(0, 1, 2))
    for p_ in range(len(PHASES)):
        log("   " + "  ".join(f"{names[p_ * nb + i]:>15s} {act[p_ * nb + i]:5.2f}/{sim[p_ * nb + i]:5.2f}" for i in range(nb)))


def leakage_test(season, week, S=500):
    """Simulate one week twice with the same random numbers: with all data, and with every
    drive on or after that week's first game deleted. Any difference = future information."""
    global build_drives
    log(f"\n== leakage test: {season} week {week} ==")
    prm = dict(DEFAULT_PRM)
    full, _ = run([season], prm, S=S, keep_sims=False, quiet=True)
    games = pl.read_parquet(FEAT / "games.parquet")
    cutoff = games.filter((pl.col("season") == season) & (pl.col("week") == week))["gameday"].min()
    orig = build_drives
    build_drives = lambda: orig().filter(pl.col("gameday") < cutoff)
    try:
        trunc, _ = run([season], prm, S=S, keep_sims=False, quiet=True)
    finally:
        build_drives = orig
    a = full.filter(pl.col("week") == week).sort("game_id", "team")
    b = trunc.filter(pl.col("week") == week).sort("game_id", "team")
    cols = ["sim_pts", "plays_mean", "plays_sd", "dropbacks_mean", "drives_mean", "p_win", "p_ot", "strength"]
    diff = max(float((a[c] - b[c]).abs().max()) for c in cols)
    ok = a.height == b.height and diff < 1e-9
    log(f"  {a.height} team-games, max difference across {len(cols)} outputs = {diff:.2e}  ->  {'PASSED' if ok else 'FAILED'}")
    return ok


# ============================================================================ main
def save_sims(store):
    OUT.mkdir(parents=True, exist_ok=True)
    for s, st in store.items():
        np.savez_compressed(OUT / f"sims_{s}.npz", game_id=np.array(st["game_id"]),
                            plays=np.concatenate(st["plays"]).astype(np.int16),
                            dropbacks=np.concatenate(st["dropbacks"]).astype(np.int16),
                            score=np.concatenate(st["score"]).astype(np.int16),
                            bplays=np.concatenate(st["bplays"]), bdrops=np.concatenate(st["bdrops"]),
                            buckets=np.array([f"{ph}:{mb}" for ph in PHASES for mb in ["<=-9", "-8..-1", "0", "1..8", ">=9"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upcoming", action="store_true", help="only simulate the upcoming games (weekly use)")
    ap.add_argument("--sims", type=int, default=None, help="simulations per game (default 2000 history, 10000 upcoming)")
    ap.add_argument("--seasons", type=str, default=None, help="e.g. 2022-2026 (default: all from 2017)")
    ap.add_argument("--leakage-test", type=str, default=None, metavar="SEASON-WEEK", help="e.g. 2025-9")
    ap.add_argument("--targets", choices=["market", "model"], default="market",
                    help="model = the model's own spreads/totals (Phase 9), written to data/sim_model/ (for the simulator only)")
    args = ap.parse_args()
    global OUT, TARGETS
    if args.targets == "model":
        TARGETS, OUT = "model", HERE / "data" / "sim_model"
        OUT.mkdir(parents=True, exist_ok=True)
        if not (OUT / "sim_params.json").exists() and (HERE / "data" / "sim" / "sim_params.json").exists():
            (OUT / "sim_params.json").write_text((HERE / "data" / "sim" / "sim_params.json").read_text(encoding="utf-8"), encoding="utf-8")
    if args.leakage_test:
        s_, w_ = (int(x) for x in args.leakage_test.split("-"))
        ok = leakage_test(s_, w_)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "leakage_test.txt").write_text("\n".join(LOG), encoding="utf-8")
        raise SystemExit(0 if ok else 1)
    OUT.mkdir(parents=True, exist_ok=True)
    prm = dict(DEFAULT_PRM)
    pp = OUT / "sim_params.json"
    if pp.exists():
        prm.update(json.loads(pp.read_text(encoding="utf-8")))
    pp.write_text(json.dumps(prm, indent=1), encoding="utf-8")
    games = pl.read_parquet(FEAT / "games.parquet")
    last_season = int(games["season"].max())
    if args.seasons:
        a, b = (int(x) for x in args.seasons.split("-"))
        seasons = list(range(a, b + 1))
    else:
        seasons = list(range(FIRST_SIM_SEASON, last_season + 1))
    t0 = time.time()
    if args.upcoming:
        S = args.sims or 10000
        log(f"== simulating upcoming games ({S:,} simulations each) ==")
        out, store = run([last_season], prm, S=S, upcoming_only=True)
        path = OUT / "team_game_sims.parquet"
        if path.exists():
            old = pl.read_parquet(path)
            out = pl.concat([old.filter(~pl.col("game_id").is_in(out["game_id"].implode())), out], how="diagonal_relaxed")
        out.sort("season", "week", "game_id", "team").write_parquet(path, compression="zstd")
        save_upcoming = {f"upcoming_{last_season}": v for v in store.values()}
        save_sims(save_upcoming)
        up = out.filter(~pl.col("played") & pl.col("game_id").is_in([g for v in store.values() for g in v["game_id"]]))
        log(f"  {up['game_id'].n_unique()} games  ({time.time() - t0:.0f}s)")
        with pl.Config(tbl_rows=-1, tbl_width_chars=160):
            log(str(up.select("game_id", "team", "target_pts", "sim_pts", "plays_mean", "plays_sd", "dropbacks_mean",
                              "drives_mean", "p_win", "p_ot").with_columns(pl.col(pl.Float64).round(2))))
        (OUT / "upcoming_report.txt").write_text("\n".join(LOG), encoding="utf-8")
        return
    else:
        S = args.sims or 2000
        log(f"== simulating seasons {seasons[0]}-{seasons[-1]} ({S:,} simulations per game) ==")
        log(f"   settings: {prm}")
        out, store = run(seasons, prm, S=S)
        log(f"  {out['game_id'].n_unique():,} games, {out.height:,} team-games  ({time.time() - t0:.0f}s)")
        out.sort("season", "week", "game_id", "team").write_parquet(OUT / "team_game_sims.parquet", compression="zstd")
        save_sims(store)
        drives = build_drives()
        drives.write_parquet(OUT / "drives.parquet", compression="zstd")
        tg = read_team_games()
        validate(out, tg, drives)
        bucket_check(store, drives, [s for s in seasons if s >= 2022])
    (OUT / "validation_report.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
