# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 7: RECEPTIONS (how many of his targets he catches)
#
#  WHAT IT DOES
#    Phase 5 gave every receiver a full distribution of his targets. This script turns
#    it into a full distribution of his RECEPTIONS - the number a receptions prop settles on.
#
#        P(R = r) = sum over t of  P(T = t)  x  P(R = r | T = t)
#                   (Phase 5 targets)          (this script's catch model)
#
#    1. Catch probability per target, before the game (mu):
#       a ridge-penalised logistic regression (a Bayesian GLM with a Gaussian prior) on
#       the player's shrunken catch-over-expected at three memory lengths, how deep his
#       targets usually are (expected completion probability, aDOT), the starting QB's
#       accuracy, the opponent's coverage, the offence, weather and the betting lines.
#       Refitted EVERY WEEK on a rolling three-season window (same rule as Phases 4-5).
#    2. Game-to-game wobble (overdispersion): in some games a receiver's targets are all
#       deep or contested, or the QB is off. So given t targets, receptions follow a
#       BETA-BINOMIAL, not a binomial. Its correlation rho depends on t, the position and
#       how much history the player has; fitted once per season by maximum likelihood on
#       out-of-sample predictions (leave-one-season-out).
#    3. The exact compound sum above, for both Phase 5 forecasts:
#         B  before inactives  (the weekly run; what you bet)
#         A  actives known     (history only; isolates the receptions model)
#       Every forecast is "IF HE PLAYS" - if he sits, the prop is void.
#    4. Validation on held-out seasons (catch model alone, full receptions, calibration of
#       P(over) at every line, comparison with the betting market), a leakage test and an
#       equivalence test.
#
#  WHAT WAS TESTED AND REJECTED (see the Code Guide for the numbers)
#    gradient boosting for catch rate (overfits: catch rate is low signal-to-noise),
#    drop rate (PFR) and separation/cushion (Next Gen Stats) features, a league-wide
#    catch-rate trend, letting catch rate depend on how many targets he gets, and a
#    direct model of receptions on top of the compound. None beat the model above.
#
#  RUN (after model_target_share.py)
#    .venv\Scripts\python.exe model_receptions.py               full history + upcoming
#    .venv\Scripts\python.exe model_receptions.py --upcoming    upcoming games only (weekly)
#    .venv\Scripts\python.exe model_receptions.py --leakage-test 2025-9
#    .venv\Scripts\python.exe model_receptions.py --equivalence-test 2026-12
#    Needs: pip install scipy
#
#  OUTPUT (data/receptions/)
#    player_receptions.parquet   one row per player-game and forecast (A/B): catch probability,
#                                mean/sd, PMF of receptions if he plays, P(over) for lines
#                                0.5 ... 9.5, the market line and our P(over) at it
#    receptions_params.json, validation_report.txt, upcoming_report.txt,
#    leakage_test.txt, equivalence_test.txt
# =============================================================================

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import betaln, expit, gammaln, logit

HERE = Path(__file__).resolve().parent
FEAT = HERE / "data" / "features"
SHARE = HERE / "data" / "share"
OUT = HERE / "data" / "receptions"
FIRST_SEASON = 2016
WINDOW_SEASONS = 3
POSITIONS = ["WR", "TE", "RB"]
K = 41                      # targets and receptions 0..40 (Phase 5 PMF length)
GLM_LAMBDA = 100.0          # ridge penalty on standardised coefficients (chosen on 2019-2021; 1-1000 tried)
LINES = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ============================================================================ 1. data
# The catch model's inputs. All are known before kickoff (as-of features from build_features.py).
#   lx*   logit of the expected completion probability of his targets (how deep / hard they are)
#   lc*   log of his catches / expected catches, shrunk to the position (his catching skill)
#   *_h3/h8/h20: short, medium and long memory (half-lives in games)
CATCH_COLS = ["lx3", "lx8", "lx20", "lc3", "lc8", "lc20", "adot_h3", "adot_h8", "adot_h20", "is_te", "is_rb",
              "leff20", "qb_cpoe", "qb_epa_db", "qb_changed", "ldef8", "ldef20", "adj_catch_oe_oppdef",
              "adj_catch_oe_off", "loff8", "adj_adot_pred", "adj_adot_oppdef", "indoor", "wind_effective",
              "precip_effective", "implied_team_total", "spread", "deep_rate_h20", "rpart_h8", "snap_h8"]


def _logit(c):
    x = pl.col(c).cast(pl.Float64).clip(0.05, 0.98)
    return (x / (1 - x)).log()


def derive(pg):
    return pg.with_columns(
        pl.col("indoor").cast(pl.Float64), pl.col("qb_changed").cast(pl.Float64),
        (pl.col("position") == "TE").cast(pl.Float64).alias("is_te"),
        (pl.col("position") == "RB").cast(pl.Float64).alias("is_rb"),
        (pl.col("season") * 100 + pl.col("week")).alias("key"),
        _logit("xcatch_rate_h3").alias("lx3"), _logit("xcatch_rate_h8").alias("lx8"), _logit("xcatch_rate_h20").alias("lx20"),
        pl.col("catch_oe_h3").log().alias("lc3"), pl.col("catch_oe_h8").log().alias("lc8"),
        pl.col("catch_oe_h20").log().alias("lc20"), pl.col("eff_games_h20").log1p().alias("leff20"),
        pl.col("def_catch_oe_h8").log().alias("ldef8"), pl.col("def_catch_oe_h20").log().alias("ldef20"),
        pl.col("off_catch_oe_h8").log().alias("loff8"))


def prepare(cutoff=None):
    """cutoff=(season, week): pretend it is the morning of that week. Drops every later row and
    hides that week's outcomes (used by the leakage test)."""
    keep = ["game_id", "gsis_id", "team", "season", "week", "wi", "position", "player_name", "played",
            "targets", "receptions", "mkt_line", "mkt_p_over", "mkt_n_books", "xcatch_rate_h3", "xcatch_rate_h8",
            "xcatch_rate_h20", "catch_oe_h3", "catch_oe_h8", "catch_oe_h20", "eff_games_h20", "def_catch_oe_h8",
            "def_catch_oe_h20", "off_catch_oe_h8", "catch_rate_h8"] + [c for c in CATCH_COLS if c not in
            ("lx3", "lx8", "lx20", "lc3", "lc8", "lc20", "is_te", "is_rb", "leff20", "ldef8", "ldef20", "loff8")]
    pg = pl.read_parquet(FEAT / "player_games.parquet").filter(
        pl.col("position").is_in(POSITIONS) & (pl.col("season") >= FIRST_SEASON)).select(list(dict.fromkeys(keep)))
    pg = derive(pg)
    sh = pl.read_parquet(SHARE / "player_targets.parquet").select(
        "tg", "gsis_id", "mode", "game_id", "season", "week", "team", "position", "player_name", "rs",
        "p_avail", "p_appear", "mean_if_plays", "pmf_if_plays")
    sh = sh.with_columns((pl.col("season") * 100 + pl.col("week")).alias("key"))
    if cutoff is not None:
        ck = cutoff[0] * 100 + cutoff[1]
        pg = pg.filter(pl.col("key") <= ck).with_columns(
            pl.when(pl.col("key") == ck).then(None).otherwise(pl.col(c)).alias(c)
            for c in ["targets", "receptions"])
        pg = pg.with_columns(pl.when(pl.col("key") == ck).then(False).otherwise(pl.col("played")).alias("played"))
        sh = sh.filter(pl.col("key") <= ck)
    return {"pg": pg, "share": sh}


def design(df):
    X = df.select([pl.col(c).cast(pl.Float64) for c in CATCH_COLS]).to_numpy()
    return np.round(X, 10)


# ============================================================================ 2. catch probability (ridge logistic GLM)
def fit_glm(X, y, t, lam=GLM_LAMBDA):
    """Binomial log-likelihood (y catches of t targets) with a N(0, 1/lam) prior on standardised
    coefficients. MAP estimate by L-BFGS with the exact gradient. Missing inputs -> the mean."""
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), np.nan_to_num((X - mu) / sd)])
    b0 = np.zeros(Z.shape[1])
    b0[0] = logit(np.clip(y.sum() / t.sum(), 0.05, 0.95))

    def f(b):
        eta = Z @ b
        ll = (y * eta - t * np.logaddexp(0, eta)).sum()
        g = Z.T @ (y - t * expit(eta))
        return -ll + lam * (b[1:] ** 2).sum() / 2, -g + np.r_[0.0, lam * b[1:]]
    r = minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
    return {"mu": mu, "sd": sd, "beta": r.x, "converged": bool(r.success), "n": int(len(X))}


def glm_eta(m, X):
    return np.column_stack([np.ones(len(X)), np.nan_to_num((X - m["mu"]) / m["sd"])]) @ m["beta"]


def training_rows(pg, s, wk):
    """Player-games with at least one target in the window [(s-3, wk), (s, wk)). wk=None -> the
    three full seasons before s."""
    lo = (s - WINDOW_SEASONS) * 100 + (wk or 0)
    hi = s * 100 + (wk or 0)
    return pg.filter(pl.col("played") & (pl.col("targets") > 0) & (pl.col("key") >= lo) & (pl.col("key") < hi)
                     ).sort("key", "game_id", "gsis_id")


def fit_catch(pg, s, wk):
    H = training_rows(pg, s, wk)
    return fit_glm(design(H), H["receptions"].to_numpy().astype(float), H["targets"].to_numpy().astype(float))


# ============================================================================ 3. overdispersion (beta-binomial rho)
def rho_design(t, is_te, is_rb, leff):
    """logit rho = c0 + c1 log(max(t,1)) + c2 TE + c3 RB + c4 log(1 + games of history)."""
    return np.column_stack([np.ones(len(t)), np.log(np.maximum(t, 1)), is_te, is_rb, leff])


def bb_logpmf(y, t, p, rho):
    rho = np.clip(rho, 1e-7, 0.5)
    s = (1 - rho) / rho
    a, b = p * s, (1 - p) * s
    return gammaln(t + 1) - gammaln(y + 1) - gammaln(t - y + 1) + betaln(y + a, t - y + b) - betaln(a, b)


def fit_rho(pg, s):
    """Fitted once per season (reproducible any week). Within the three seasons before s, each
    season's catch probabilities come from a GLM fitted on the other two (out of sample, so the
    wobble is not understated). Then maximise the beta-binomial likelihood over the rho function."""
    seasons = list(range(s - WINDOW_SEASONS, s))
    H = training_rows(pg, s, None)
    eta = np.full(H.height, np.nan)
    hs = H["season"].to_numpy()
    for v in seasons:
        tr, te = hs != v, hs == v
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        m = fit_glm(design(H.filter(pl.Series(tr))), H["receptions"].to_numpy()[tr].astype(float),
                    H["targets"].to_numpy()[tr].astype(float))
        eta[te] = glm_eta(m, design(H.filter(pl.Series(te))))
    ok = np.isfinite(eta)
    if ok.sum() < 2000:   # first seasons: not enough out-of-sample history -> constant fallback
        return {"c": [float(logit(0.01)), 0.0, 0.0, 0.0, 0.0], "n": int(ok.sum()), "fallback": True}
    y = H["receptions"].to_numpy()[ok].astype(float)
    t = H["targets"].to_numpy()[ok].astype(float)
    p = expit(eta[ok])
    Z = rho_design(t, H["is_te"].to_numpy()[ok], H["is_rb"].to_numpy()[ok], H["leff20"].to_numpy()[ok])
    m2 = t >= 2          # one target carries no information about rho
    f = lambda c: -bb_logpmf(y[m2], t[m2], p[m2], expit(Z[m2] @ c)).sum()
    r = minimize(f, np.array([logit(0.01), 0, 0, 0, 0]), method="Nelder-Mead",
                 options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-4})
    r = minimize(f, r.x, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-5})
    nll_bin = -bb_logpmf(y[m2], t[m2], p[m2], np.full(m2.sum(), 1e-7)).sum()
    return {"c": [float(v) for v in r.x], "n": int(m2.sum()), "fallback": False,
            "loglik_gain_vs_binomial": float(nll_bin - r.fun)}


def rho_matrix(c, is_te, is_rb, leff):
    tt = np.log(np.maximum(np.arange(K), 1.0))
    c = np.asarray(c)
    return expit(c[0] + c[1] * tt[None, :] + (c[2] * is_te + c[3] * is_rb + c[4] * leff)[:, None])


# ============================================================================ 4. the compound
_T = np.arange(K)[:, None]
_R = np.arange(K)[None, :]
_LC = np.where(_R <= _T, gammaln(_T + 1) - gammaln(_R + 1) - gammaln(np.maximum(_T - _R, 0) + 1), 0.0)


def cond_pmf(mu, rho_t):
    """P(R = r | T = t) for every t, r: a (n, K, K) array of beta-binomials."""
    rho = np.clip(rho_t, 1e-7, 0.5)
    s = (1 - rho) / rho
    a = (mu[:, None] * s)[:, :, None]
    b = ((1 - mu)[:, None] * s)[:, :, None]
    lp = _LC[None] + betaln(_R[None] + a, np.maximum(_T[None] - _R[None], 0) + b) - betaln(a, b)
    P = np.where(_R[None] <= _T[None], np.exp(lp), 0.0)
    return P / P.sum(2, keepdims=True)


def compound(pT, mu, rho_t, chunk=3000):
    out = np.empty((len(mu), K))
    for i in range(0, len(mu), chunk):
        out[i:i + chunk] = np.einsum("nt,ntr->nr", pT[i:i + chunk], cond_pmf(mu[i:i + chunk], rho_t[i:i + chunk]))
    return out


def pmf_matrix(lists):
    M = np.zeros((len(lists), K))
    for i, v in enumerate(lists):
        v = np.asarray(v, float)[:K]
        M[i, :len(v)] = v
    s = M.sum(1, keepdims=True)
    return np.where(s > 0, M / np.where(s > 0, s, 1), np.eye(K)[0][None, :])


# ============================================================================ 5. the walk-forward run
def week_rows(D, s, wk):
    """Phase 5 forecasts (A and B) for week wk of season s, joined to the pregame features.
    A candidate who did not appear in that game has no feature row: he gets his most recent
    earlier row (stale team context; only void bets, flagged)."""
    sh = D["share"].filter((pl.col("season") == s) & (pl.col("week") == wk))
    if sh.height == 0:
        return sh
    pg = D["pg"]
    feat_cols = ["game_id", "gsis_id"] + [c for c in CATCH_COLS if c not in ("is_te", "is_rb")] + ["leff20"]
    feat_cols = list(dict.fromkeys(feat_cols))
    cur = pg.filter(pl.col("key") == s * 100 + wk).select(feat_cols + ["played", "targets", "receptions",
                                                                       "mkt_line", "mkt_p_over", "mkt_n_books"])
    F = sh.join(cur, on=["game_id", "gsis_id"], how="left").with_columns(pl.col("lx8").is_null().alias("features_stale"))
    miss = F.filter(pl.col("features_stale")).select("tg", "gsis_id", "mode", "key")
    if miss.height:
        prev = (pg.filter(pl.col("key") < s * 100 + wk).sort("gsis_id", "key")
                .select(["gsis_id", "key"] + [c for c in feat_cols if c not in ("game_id", "gsis_id")]))
        fill = (miss.sort("gsis_id", "key").join_asof(prev, on="key", by="gsis_id", strategy="backward",
                                                      check_sortedness=False).drop("key"))
        F = F.join(fill, on=["tg", "gsis_id", "mode"], how="left", suffix="_prev")
        F = F.with_columns([pl.coalesce(pl.col(c), pl.col(f"{c}_prev")).alias(c)
                            for c in feat_cols if c not in ("game_id", "gsis_id")])
        F = F.drop([c for c in F.columns if c.endswith("_prev")])
    F = F.with_columns(pl.col("played").fill_null(False))
    F = F.with_columns((pl.col("position") == "TE").cast(pl.Float64).alias("is_te"),
                       (pl.col("position") == "RB").cast(pl.Float64).alias("is_rb"))
    return F.sort("mode", "tg", "gsis_id")


def forecast(F, glm, rho_c):
    X = design(F)
    mu = expit(glm_eta(glm, X))
    leff = F["leff20"].fill_null(0.0).to_numpy()
    rt = rho_matrix(rho_c, F["is_te"].to_numpy(), F["is_rb"].to_numpy(), leff)
    pT = pmf_matrix(F["pmf_if_plays"].to_list())
    R = compound(pT, mu, rt)
    k = np.arange(K)
    mean = R @ k
    sd = np.sqrt(np.maximum(R @ k ** 2 - mean ** 2, 0))
    Fc = np.cumsum(R, 1)
    cols = {f"p_over_{ln}": 1 - Fc[:, int(np.floor(ln))] for ln in LINES}
    ml = F["mkt_line"].cast(pl.Float64).to_numpy()
    okm = np.isfinite(ml)
    ml_f = np.where(okm, ml, 0.0)
    # P(over) at the market line; an integer line can push (counted as neither)
    li = np.clip(np.floor(ml_f).astype(int), 0, K - 1)
    p_over_m = 1 - Fc[np.arange(len(mu)), li]
    p_push = np.where(np.abs(ml_f - np.round(ml_f)) < 1e-9, R[np.arange(len(mu)), np.clip(np.round(ml_f).astype(int), 0, K - 1)], 0.0)
    out = F.select("tg", "gsis_id", "mode", "game_id", "season", "week", "team", "player_name", "position", "rs",
                   "p_avail", "p_appear", "mean_if_plays", "played", "targets", "receptions", "features_stale",
                   "mkt_line", "mkt_p_over", "mkt_n_books").rename({"mean_if_plays": "targets_mean"})
    out = out.with_columns(pl.Series("catch_prob", mu), pl.Series("rho_5", rt[:, 5]),
                           pl.Series("rec_mean", mean), pl.Series("rec_sd", sd),
                           pl.Series("pmf", [r.astype(np.float32).tolist() for r in R]),
                           *[pl.Series(c, v) for c, v in cols.items()],
                           pl.Series("p_over_mkt", np.where(okm, p_over_m, np.nan)),
                           pl.Series("p_push_mkt", np.where(okm, p_push, np.nan)))
    return out


def _run(D, seasons, upcoming_only=False, only_week=None, upto_week=None, quiet=False):
    outs, params = [], {}
    t0 = time.time()
    if upcoming_only:   # games not yet played (a week whose Thursday game is done still counts)
        done = D["pg"].filter(pl.col("played"))["game_id"].unique().to_list()
        D = dict(D, share=D["share"].filter(~pl.col("game_id").is_in(done)))
    for s in seasons:
        weeks = D["share"].filter(pl.col("season") == s)
        wl = sorted(weeks["week"].unique().to_list())
        if only_week is not None:
            wl = [w for w in wl if w == only_week]
        if upto_week is not None:
            wl = [w for w in wl if w <= upto_week]
        if not wl:
            continue
        rho = fit_rho(D["pg"], s)
        params[str(s)] = {"rho_function": rho}
        for wk in wl:
            glm = fit_catch(D["pg"], s, wk)
            params[f"{s}-{wk:02d}"] = {"n_train": glm["n"], "converged": glm["converged"],
                                       "beta_per_sd": dict(zip(["intercept"] + CATCH_COLS, np.round(glm["beta"], 4).tolist()))}
            F = week_rows(D, s, wk)
            if F.height:
                outs.append(forecast(F, glm, rho["c"]))
            if not quiet:
                print(f"\r  {s} week {wk:>2}  ({time.time() - t0:.0f}s)", end="", flush=True)
    if not quiet:
        print()
    return (pl.concat(outs, how="diagonal_relaxed") if outs else pl.DataFrame()), params


# ============================================================================ 6. validation
def score(P, y):
    n, Kp = P.shape
    y = np.clip(y.astype(int), 0, Kp - 1)
    F = np.cumsum(P, 1)
    lo = np.where(y > 0, F[np.arange(n), np.maximum(y - 1, 0)], 0.0)
    hi = F[np.arange(n), y]
    pit = lo + np.random.default_rng(0).random(n) * (hi - lo)
    ind = (np.arange(Kp)[None] >= y[:, None])
    mean = P @ np.arange(Kp)
    return {"log": float(np.log(np.maximum(P[np.arange(n), y], 1e-12)).mean()), "rps": float(((F - ind) ** 2).sum(1).mean()),
            "mae": float(np.abs(mean - y).mean()), "bias": float((mean - y).mean()),
            "cover80": float(((pit > 0.1) & (pit < 0.9)).mean()), "pit": np.histogram(pit, 10, (0, 1))[0] / max(n, 1)}


def _baseline_pmfs(V, D):
    """Comparison forecasts built from the same Phase 5 targets:
       binomial  - same catch probability, no game-to-game wobble
       naive     - player's own shrunken historical catch rate (catch_rate_h8), binomial
       negbin    - a count distribution with the same mean (what a direct mean model gives)"""
    pT = pmf_matrix(V["pmf_t"].to_list())
    mu = V["catch_prob"].to_numpy()
    tiny = np.full((len(mu), K), 1e-7)
    out = {"binomial": compound(pT, mu, tiny)}
    cr = V["catch_rate_h8"].fill_null(0.66).to_numpy().clip(0.05, 0.98)
    out["naive"] = compound(pT, cr, tiny)
    m = V["rec_mean"].to_numpy()
    r = 25.0
    k = np.arange(K)[None, :]
    lp = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + m[:, None])) + k * np.log(np.maximum(m[:, None], 1e-9) / (r + m[:, None]))
    nb = np.exp(lp)
    out["negbin"] = nb / nb.sum(1, keepdims=True)
    return out


def validate(out, D, tune=(2019, 2021), held=(2022, 2026)):
    log("=" * 78)
    log("PHASE 7 VALIDATION - receptions (all forecasts made walk-forward, refit weekly)")
    log(f"tuning seasons {tune[0]}-{tune[1]}, held-out {held[0]}-{held[1]} (never used for any choice)")
    log("=" * 78)
    pg = D["pg"]
    H = out.filter(pl.col("played") & pl.col("receptions").is_not_null())
    # ---------- (a) the catch model alone, given the ACTUAL targets
    log("\n(a) CATCH MODEL ALONE: P(receptions | actual targets), player-games with >= 1 target")
    C = H.filter((pl.col("mode") == "A") & (pl.col("targets") > 0)).join(
        pg.select("game_id", "gsis_id", "catch_rate_h8", "leff20"), on=["game_id", "gsis_id"], how="left")
    params = D.get("params", {})
    for lo, hi, lab in [(tune[0], tune[1], "tuning"), (held[0], held[1], "held-out")]:
        q = C.filter(pl.col("season").is_between(lo, hi))
        y = q["receptions"].to_numpy().astype(float)
        t = q["targets"].to_numpy().astype(float)
        mu = q["catch_prob"].to_numpy()
        pos = q["position"].to_numpy()
        pm = {p: (y[pos == p].sum() / t[pos == p].sum()) for p in POSITIONS}   # in-sample position means (generous)
        cr = q["catch_rate_h8"].fill_null(0.66).to_numpy().clip(0.05, 0.98)
        cr = cr * (y.sum() / (t * cr).sum())                                     # recalibrated (generous)
        rho = np.array([expit(np.asarray(params.get(str(s), {}).get("rho_function", {}).get("c", [logit(0.01), 0, 0, 0, 0])) @
                              np.r_[1, np.log(max(tt, 1)), te, rb, le])
                        for s, tt, te, rb, le in zip(q["season"].to_numpy(), t, q["is_te"].to_numpy() if "is_te" in q.columns
                                                     else (pos == "TE").astype(float),
                                                     (pos == "RB").astype(float), q["leff20"].fill_null(0).to_numpy())])
        tiny = np.full(len(y), 1e-7)
        res = {"position average": bb_logpmf(y, t, np.array([pm[p] for p in pos]), tiny).mean(),
               "own catch rate h8": bb_logpmf(y, t, cr, tiny).mean(),
               "GLM, binomial": bb_logpmf(y, t, mu, tiny).mean(),
               "GLM, beta-binomial": bb_logpmf(y, t, mu, rho).mean()}
        log(f"  {lab} ({q.height:,} player-games): mean log-likelihood (higher is better)")
        for k_, v in res.items():
            log(f"     {k_:22s} {v:.5f}")
        log(f"     catch rate actual {y.sum() / t.sum():.4f}  predicted {(t * mu).sum() / t.sum():.4f}")
    q = C.filter(pl.col("season").is_between(*held))
    y = q["receptions"].to_numpy().astype(float); t = q["targets"].to_numpy().astype(float); mu = q["catch_prob"].to_numpy()
    log("  held-out calibration by predicted catch probability (per target):")
    edges = np.quantile(mu, np.linspace(0, 1, 6))
    for i in range(5):
        m = (mu >= edges[i]) & (mu <= edges[i + 1] if i == 4 else mu < edges[i + 1])
        log(f"     predicted {(t[m] * mu[m]).sum() / t[m].sum():.3f}   actual {y[m].sum() / t[m].sum():.3f}   targets {int(t[m].sum()):,}")
    log("  held-out by position:")
    for p in POSITIONS:
        m = q["position"].to_numpy() == p
        log(f"     {p}: predicted {(t[m] * mu[m]).sum() / t[m].sum():.3f}   actual {y[m].sum() / t[m].sum():.3f}")
    v = (y - t * mu) ** 2
    b = t * mu * (1 - mu)
    cs = {k_: np.asarray(v_.get("rho_function", {}).get("c", [logit(0.01), 0, 0, 0, 0])) for k_, v_ in params.items() if "-" not in k_}
    posq = q["position"].to_numpy()
    rq = np.array([expit(cs.get(str(s_), np.array([logit(0.01), 0, 0, 0, 0])) @ np.r_[1, np.log(max(tt, 1)), float(p_ == "TE"), float(p_ == "RB"), le])
                   for s_, tt, p_, le in zip(q["season"].to_numpy(), t, posq, q["leff20"].fill_null(0).to_numpy())])
    log("  held-out spread: actual variance / binomial variance, by targets (game-to-game wobble)")
    for lo, hi in [(2, 4), (4, 7), (7, 11), (11, 41)]:
        m = (t >= lo) & (t < hi)
        log(f"     {lo:>2}-{hi - 1:<2} targets: actual {v[m].sum() / b[m].sum():.3f}   beta-binomial model "
            f"{(b[m] * (1 + (t[m] - 1) * rq[m])).sum() / b[m].sum():.3f}   ({int(m.sum()):,} player-games)")
    # ---------- (b) full receptions forecasts
    log("\n(b) RECEPTIONS: full forecast (Phase 5 targets x catch model), player-games he played")
    V = H.join(D["share"].select("tg", "gsis_id", "mode", pl.col("pmf_if_plays").alias("pmf_t")),
               on=["tg", "gsis_id", "mode"], how="left").join(
        pg.select("game_id", "gsis_id", "catch_rate_h8"), on=["game_id", "gsis_id"], how="left")
    for mode, lab in [("B", "before inactives (the bettable forecast)"), ("A", "actives known")]:
        for lo, hi, tl in [(tune[0], tune[1], "tuning"), (held[0], held[1], "held-out")]:
            q = V.filter((pl.col("mode") == mode) & pl.col("season").is_between(lo, hi))
            P = pmf_matrix(q["pmf"].to_list())
            y = q["receptions"].to_numpy()
            sc = score(P, y)
            log(f"  {mode} {lab}, {tl} ({q.height:,}): log {sc['log']:.5f}  RPS {sc['rps']:.4f}  MAE {sc['mae']:.4f}  "
                f"bias {sc['bias']:+.4f}  in middle 80%: {sc['cover80']:.3f}")
            if tl == "held-out":
                log("      PIT tenths (0.100 each is perfect): " + " ".join(f"{x:.3f}" for x in sc["pit"]))
                bl = _baseline_pmfs(q, D)
                for k_, Pb in bl.items():
                    s2 = score(Pb, y)
                    log(f"      vs {k_:9s}: log {s2['log']:.5f}  RPS {s2['rps']:.4f}  (difference {sc['log'] - s2['log']:+.5f})")
    # ---------- (c) P(over) calibration at every line (B, held-out)
    log("\n(c) P(OVER x.5) CALIBRATION, before inactives, held-out: predicted vs actual")
    q = out.filter((pl.col("mode") == "B") & pl.col("played") & pl.col("season").is_between(*held))
    y = q["receptions"].to_numpy()
    for ln in LINES[:8]:
        p = q[f"p_over_{ln}"].to_numpy()
        o = (y > ln).astype(float)
        m = (p > 0.05) & (p < 0.95)
        bins = np.array([0, .2, .35, .5, .65, .8, 1.0])
        parts = []
        for i in range(len(bins) - 1):
            mm = m & (p >= bins[i]) & (p < bins[i + 1])
            if mm.sum() >= 30:
                parts.append(f"{p[mm].mean():.2f}->{o[mm].mean():.2f}")
        log(f"  over {ln}: " + "  ".join(parts))
    # ---------- (d) the betting market (morning consensus, before inactives)
    log("\n(d) AGAINST THE BETTING MARKET (no-vig morning consensus; pushes excluded)")
    q = out.filter((pl.col("mode") == "B") & pl.col("played") & pl.col("mkt_line").is_not_null() &
                   (pl.col("receptions").cast(pl.Float64) != pl.col("mkt_line")))
    if q.height > 200:
        o = (q["receptions"].to_numpy() > q["mkt_line"].to_numpy()).astype(float)
        pm_ = np.clip(q["mkt_p_over"].to_numpy(), 1e-4, 1 - 1e-4)
        po = q["p_over_mkt"].to_numpy()
        pp = np.nan_to_num(q["p_push_mkt"].to_numpy())
        po = np.clip(po / np.maximum(1 - pp, 1e-9), 1e-4, 1 - 1e-4)
        ll = lambda p: float(-(o * np.log(p) + (1 - o) * np.log(1 - p)).mean())
        log(f"  {q.height:,} props, seasons {q['season'].min()}-{q['season'].max()}. Overs hit {o.mean():.3f}; "
            f"market said {pm_.mean():.3f}; we said {po.mean():.3f}")
        log(f"  log loss (lower is better): market {ll(pm_):.4f}   ours {ll(po):.4f}")
        X = np.column_stack([np.ones(len(o)), logit(pm_), logit(po)])
        f = lambda b: -(o * (X @ b) - np.logaddexp(0, X @ b)).sum()
        b = minimize(f, np.array([0.0, 1.0, 0.0]), method="BFGS").x
        p = expit(X @ b)
        se = np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)))
        log(f"  stacking test  logit P(over) = a + b*logit(market) + c*logit(ours):")
        log(f"     a {b[0]:+.3f} ({se[0]:.3f})   b {b[1]:.3f} ({se[1]:.3f})   c {b[2]:.3f} ({se[2]:.3f})")
        log(f"     c > 0 by {b[2] / se[2]:.1f} standard errors -> {'our forecast carries information the market lacks' if b[2] / se[2] > 2 else 'no clear information beyond the market'}")
        log("  (the market is sharper on its own; Phase 8 decides how to combine and when to bet)")
    log("")


# ============================================================================ 7. tests
def _week_output(D, s, wk):
    o, _ = _run(D, [s], only_week=wk, quiet=True)
    return o.sort("mode", "tg", "gsis_id")


def leakage_test(season, week):
    """Forecasts for (season, week) made with all data vs with everything after that morning
    deleted and that week's outcomes hidden. They must be identical."""
    full = _week_output(prepare(), season, week)
    cut = _week_output(prepare(cutoff=(season, week)), season, week)
    a = np.vstack(full["pmf"].to_list())
    b = np.vstack(cut["pmf"].to_list())
    d = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
    ok = a.shape == b.shape and d < 1e-12
    msg = (f"LEAKAGE TEST {season} week {week}: {full.height} forecasts. max |difference| in receptions PMFs = {d:.3g}"
           f" -> {'PASSED' if ok else 'FAILED'}")
    log(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leakage_test.txt").write_text(msg + "\n", encoding="utf-8")
    return ok


def equivalence_test(season, week):
    """The backtest (one pass through the season, refitting each week) must give exactly what a
    single weekly run on that morning gives."""
    D = prepare()
    chain, _ = _run(D, [season], upto_week=week, quiet=True)
    chain = chain.filter(pl.col("week") == week).sort("mode", "tg", "gsis_id")
    single = _week_output(D, season, week)
    a = np.vstack(chain["pmf"].to_list())
    b = np.vstack(single["pmf"].to_list())
    d = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
    ok = a.shape == b.shape and d < 1e-12
    msg = (f"EQUIVALENCE TEST {season} week {week}: {single.height} forecasts. max |difference| backtest vs weekly run = "
           f"{d:.3g} -> {'PASSED' if ok else 'FAILED'}")
    log(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equivalence_test.txt").write_text(msg + "\n", encoding="utf-8")
    return ok


# ============================================================================ 8. save + report
def upcoming_report(out, D):
    last = D["pg"].filter(pl.col("played"))["key"].max()
    up = out.filter((pl.col("mode") == "B") & ((pl.col("season") * 100 + pl.col("week")) > last))
    if up.height == 0:
        return
    k = (up["season"] * 100 + up["week"]).min()
    s, wk = divmod(int(k), 100)
    up = up.filter((pl.col("season") == s) & (pl.col("week") == wk)).sort("rec_mean", descending=True)
    lines = [f"UPCOMING {s} week {wk}: receptions IF HE PLAYS (before inactives). Top 60 by forecast.",
             f"{'player':24s} {'pos':3s} {'team':4s} {'status':12s} {'plays':>5s} {'tgt':>5s} {'catch':>5s} {'rec':>5s} "
             f"{'sd':>4s} {'line':>5s} {'P(over)':>7s} {'mkt':>5s}"]
    for r in up.head(60).iter_rows(named=True):
        ml, mp = r["mkt_line"], r["mkt_p_over"]
        line = f"{ml:5.1f}" if ml is not None else ""
        ours = f"{r['p_over_mkt']:7.1%}" if ml is not None else ""
        mkt = f"{mp:5.1%}" if mp is not None else ""
        lines.append(f"{(r['player_name'] or '')[:24]:24s} {r['position']:3s} {r['team']:4s} {(r['rs'] or '')[:12]:12s} "
                     f"{r['p_avail']:5.0%} {r['targets_mean']:5.1f} {r['catch_prob']:5.0%} {r['rec_mean']:5.2f} "
                     f"{r['rec_sd']:4.1f} {line:>5s} {ours:>7s} {mkt:>5s}")
    (OUT / "upcoming_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:25]))


def save(out, params):
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / "player_receptions.parquet")
    (OUT / "receptions_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upcoming", action="store_true")
    ap.add_argument("--leakage-test")
    ap.add_argument("--equivalence-test")
    a = ap.parse_args()
    if a.leakage_test:
        s, w = map(int, a.leakage_test.split("-"))
        return leakage_test(s, w)
    if a.equivalence_test:
        s, w = map(int, a.equivalence_test.split("-"))
        return equivalence_test(s, w)
    t0 = time.time()
    D = prepare()
    seasons = sorted(D["share"]["season"].unique().to_list())
    if a.upcoming:
        prev = pl.read_parquet(OUT / "player_receptions.parquet") if (OUT / "player_receptions.parquet").exists() else None
        new, params = _run(D, seasons[-1:], upcoming_only=True)
        pf = OUT / "receptions_params.json"
        if pf.exists():
            params = {**json.loads(pf.read_text(encoding="utf-8")), **params}
        if prev is not None:
            new = pl.concat([prev.join(new.select("tg", "gsis_id", "mode"), on=["tg", "gsis_id", "mode"], how="anti"), new],
                            how="diagonal_relaxed")
        save(new, params)
        upcoming_report(new, D)
        return
    log(f"running {seasons[0]}-{seasons[-1]} walk-forward (weekly refit) ...")
    out, params = _run(D, seasons)
    D["params"] = params
    save(out, params)
    validate(out, D)
    (OUT / "validation_report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    upcoming_report(out, D)
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
