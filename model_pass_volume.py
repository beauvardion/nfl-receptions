# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 4: PASS VOLUME (dropbacks, pass attempts, targets)
#
#  WHAT IT DOES
#    Phase 3 simulated every game drive by drive and recorded, for each simulated
#    game, how many plays each team ran in each GAME-SCRIPT BUCKET (score margin x
#    game phase). This script decides how many of those plays are passes for THIS
#    team against THIS opponent, and how many passes become targets:
#
#      plays in bucket b --(pass rate p_b)--> dropbacks --(no sack/scramble)--> attempts
#                                                         --(not thrown away)--> targets
#
#    1. Data: real plays and dropbacks per team-game per bucket; sacks, scrambles,
#       targets per team-game.
#    2. Point-in-time rates for quarterbacks, offenses and defenses (exponentially
#       decayed, empirical-Bayes shrunk) for the conversion links.
#    3. Three GLMMs (logistic regressions with random effects per team-game), fitted by
#       maximising the marginal likelihood directly (L-BFGS, Gauss-Hermite quadrature):
#         - pass rate per bucket: bucket baselines + team tendency (own surplus passing vs
#           these baselines, opponent-adjusted pass rate over expected), quarterback, ...
#           with FOUR correlated random effects per team-game - early game, late trailing,
#           late not trailing, two-minute - because late-game passing varies far more from
#           game to game than early-game passing (tested against 1, 2, 3 and 5 effects)
#         - attempt rate per dropback (sacks and scrambles): the quarterback's shrunk rate
#         - target rate per attempt (throwaways): the quarterback's shrunk rate
#       REFITTED EVERY WEEK on a rolling window: all games in the three seasons before that
#       week. This is exactly what the weekly run does, so the backtest reproduces it (checked
#       by --equivalence-test). Weekly vs once-per-season refitting, same games: better on every
#       score in 2018-2021 (2-3 SE) and on log score in 2022+ (1-1.7 SE).
#       Tested and rejected (no held-out gain): opponent tendency, weather/spread effects,
#       team/opponent conversion history, a hierarchical in-season league drift term, and
#       correlation between the three links (|r| <= 0.05).
#    4. Combine with the stored Phase 3 simulations: for every simulated game, draw the
#       game's random effects and binomial counts -> full distributions of team
#       dropbacks, attempts and targets, with game script built in.
#    5. Validation on held-out seasons vs smooth baselines, plus a leakage test.
#
#  RUN (after build_features.py and model_game_sim.py)
#    .venv\Scripts\python.exe model_pass_volume.py              full history + upcoming
#    .venv\Scripts\python.exe model_pass_volume.py --upcoming   upcoming games only (weekly)
#    .venv\Scripts\python.exe model_pass_volume.py --leakage-test 2025-9
#    .venv\Scripts\python.exe model_pass_volume.py --equivalence-test 2026-13
#    A full run fits ~200 models (one per week); seasons run in parallel (--workers, default
#    cores - 1). The weekly run fits one model, about 2 minutes.
#
#  OUTPUT (data/volume/)
#    team_volume.parquet       per team-game: dropbacks / attempts / targets summaries + PMFs
#    volume_sims_<season>.npz  500 simulated games per team-game (same paths as Phase 3)
#    volume_params.json        fitted coefficients per week, key "season-week" (for inspection)
#    validation_report.txt
# =============================================================================

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

import model_game_sim as gs          # Phase 3: drive table, buckets, scoring helpers

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
FEAT = HERE / "data" / "features"
SIM = HERE / "data" / "sim"
OUT = HERE / "data" / "volume"
FIRST_SEASON = 2016
NB = gs.N_BUCKETS
BUCKET_NAMES = [f"{ph}:{mb}" for ph in gs.PHASES for mb in ["<=-9", "-8..-1", "0", "1..8", ">=9"]]
PHASE_OF_BUCKET = np.repeat(np.arange(len(gs.PHASES)), len(gs.MARGIN_EDGES) + 1)

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ============================================================================ 1. data
def bucket_table():
    """Real plays and dropbacks per (team-game, script bucket), using exactly the same bucket
    definition as the Phase 3 simulator (offense margin at drive start x game phase)."""
    d = gs.build_drives().filter(pl.col("half") != "Overtime")
    hc = d["half"].replace_strict(gs.HALF_CODE).to_numpy()
    d = d.with_columns(pl.Series("b", gs.bucket_index(d["margin"].to_numpy().astype(float), hc,
                                                      d["hs_start"].to_numpy().astype(float))))
    return (d.group_by("game_id", pl.col("offense").alias("team"), "b")
            .agg(pl.col("plays").sum().alias("n"), pl.col("dropbacks").sum().alias("y")))


def decayed_prior(df, key, num, den, half_life):
    """Exponentially decayed sums of num and den over EARLIER games of the same key (team,
    QB, ...), on the global week clock `wi`. Uses S_i = r^wi * (cumsum(x r^-wi) - x_i r^-wi),
    so the whole table is computed in one pass; the current game is excluded."""
    r = 0.5 ** (1.0 / half_life)
    df = df.sort(key, "wi")
    sc = r ** (-pl.col("wi"))
    out = df.with_columns(
        ((pl.col(num).fill_null(0) * sc).cum_sum().over(key) - pl.col(num).fill_null(0) * sc).alias("_n"),
        ((pl.col(den).fill_null(0) * sc).cum_sum().over(key) - pl.col(den).fill_null(0) * sc).alias("_d"))
    return out.with_columns((pl.col("_n") * r ** pl.col("wi")).alias(f"{num}_{key}_dec"),
                            (pl.col("_d") * r ** pl.col("wi")).alias(f"{den}_{key}_dec")).drop("_n", "_d")


def qb_decayed_asof(df, num, den, half_life):
    """Decayed sums of num and den over the PROJECTED starter's earlier games. His record is
    built from the games he actually started (qb_actual); each team-game looks it up for the
    QB projected to start it (qb_id), as of the week before. Same rule in history and upcoming."""
    r = 0.5 ** (1.0 / half_life)
    h = (df.filter(pl.col("qb_actual").is_not_null() & pl.col("played"))
         .select(pl.col("qb_actual").alias("qb_id"), "wi", pl.col(num).fill_null(0).alias("_x"),
                 pl.col(den).fill_null(0).alias("_y")).sort("qb_id", "wi"))
    sc = r ** (-pl.col("wi"))
    h = h.with_columns(((pl.col("_x") * sc).cum_sum().over("qb_id") * r ** pl.col("wi")).alias("_n"),
                       ((pl.col("_y") * sc).cum_sum().over("qb_id") * r ** pl.col("wi")).alias("_d"))
    h = h.select("qb_id", pl.col("wi").cast(pl.Float64).alias("_wq"), "_n", "_d").sort("_wq")
    q = (df.with_row_index("_row").select("_row", "qb_id", "wi")
         .with_columns((pl.col("wi").cast(pl.Float64) - 1e-6).alias("_wb")).sort("_wb")
         .join_asof(h, left_on="_wb", right_on="_wq", by="qb_id", strategy="backward", check_sortedness=False))
    dec = (r ** (pl.col("wi") - pl.col("_wq"))).fill_null(0.0)
    q = q.select("_row", (pl.col("_n").fill_null(0) * dec).alias(f"{num}_qb_id_dec"),
                 (pl.col("_d").fill_null(0) * dec).alias(f"{den}_qb_id_dec")).sort("_row")
    out = df.drop([c for c in (f"{num}_qb_id_dec", f"{den}_qb_id_dec") if c in df.columns])
    return out.with_columns(q[f"{num}_qb_id_dec"], q[f"{den}_qb_id_dec"])


def team_table():
    """One row per team-game (played and upcoming) with outcomes and pregame features."""
    tg = pl.read_parquet(FEAT / "team_games.parquet")
    keep = ["game_id", "season", "week", "wi", "gameday", "team", "opponent", "is_home", "played", "game_type",
            "qb_id", "qb_actual", "dropbacks", "pass_attempts", "sacks", "scrambles", "targets", "plays",
            "adj_proe_off", "adj_proe_oppdef", "adj_proe_pred", "off_proe_h8", "def_proe_h8", "qb_epa_db", "qb_cpoe",
            "qb_sack_rate", "qb_changed", "qb_career_dropbacks", "spread", "implied_team_total", "wx_wind_mph",
            "wx_precip_in", "indoor", "adj_dropbacks_pred", "adj_targets_pred"]
    t = tg.select([c for c in keep if c in tg.columns]).with_columns(
        pl.col("pass_attempts").cast(pl.Float64), pl.col("targets").cast(pl.Float64))
    return team_table_recompute(t)


def team_table_recompute(t):
    """Add the decayed QB / offense / opponent-allowed conversion rates (point-in-time)."""
    t = t.drop([c for c in t.columns if c.endswith("_dec")])
    # defensive side: what this team's OPPONENT allowed in earlier games
    allowed = t.select("game_id", pl.col("team").alias("opponent"), "wi",
                       pl.col("dropbacks").alias("a_db"), pl.col("pass_attempts").alias("a_att"),
                       pl.col("targets").alias("a_tg"))
    if "qb_actual" not in t.columns:          # older feature files: starter = qb_id
        t = t.with_columns(pl.col("qb_id").alias("qb_actual"))
    t = qb_decayed_asof(t, "pass_attempts", "dropbacks", 16.0)
    t = qb_decayed_asof(t, "targets", "pass_attempts", 16.0)
    t = decayed_prior(t, "team", "pass_attempts", "dropbacks", 8.0)
    t = decayed_prior(t, "team", "targets", "pass_attempts", 8.0)
    allowed = decayed_prior(allowed, "opponent", "a_att", "a_db", 8.0)
    allowed = decayed_prior(allowed, "opponent", "a_tg", "a_att", 8.0)
    t = t.join(allowed.drop("wi", "a_db", "a_att", "a_tg"), on=["game_id", "opponent"], how="left")
    return t


# ============================================================================ 2. GLMM fitting
GH_NODES, GH_WEIGHTS = np.polynomial.hermite.hermgauss(15)


def fit_binomial(X, y, n, off, w, lam, beta0=None, iters=25):
    """Weighted binomial logistic regression with an offset and an L2 penalty (Gaussian prior),
    by Newton's method with a backtracking line search."""
    P = X.shape[1]
    beta = np.zeros(P) if beta0 is None else beta0.copy()

    def obj(b):
        eta = X @ b + off
        return -np.sum(w * (y * eta - n * np.logaddexp(0, eta))) + 0.5 * np.sum(lam * b ** 2)

    f = obj(beta)
    for _ in range(iters):
        mu = sigmoid(X @ beta + off)
        g = X.T @ (w * (y - n * mu)) - lam * beta
        H = X.T @ (X * (w * n * mu * (1 - mu))[:, None]) + np.diag(lam)
        step = np.linalg.solve(H + 1e-9 * np.eye(P), g)
        t = 1.0
        while True:
            bn = beta + t * step
            fn = obj(bn)
            if fn <= f + 1e-12 or t < 1e-4:
                break
            t /= 2
        done = f - fn < 1e-9 * max(1.0, abs(f))
        beta, f = bn, fn
        if done:
            break
    return beta


def fit_glmm(X, y, n, group, lam, beta0=None, sigma0=None):
    """Logistic GLMM with a normal random intercept per group (team-game):
        logit p_ij = x_ij' beta + u_i,   u_i ~ N(0, sigma^2)
    The one-dimensional case of fit_glmm_mv below (15 Gauss-Hermite nodes), fitted by direct
    maximisation of the marginal likelihood. (The first version used EM, which stopped ~0.01-0.03
    short of the optimum for sigma.) Returns beta, sigma."""
    S0 = None if sigma0 is None else np.array([[sigma0 ** 2]])
    beta, S = fit_glmm_mv(X, y, n, group, np.zeros(len(y), dtype=np.int64), 1, lam, beta0=beta0, S0=S0, npts=15)
    return beta, float(np.sqrt(S[0, 0]))


def glmm_loglik(X, y, n, group, beta, sigma, row_w=None):
    """Marginal log-likelihood per group (random effect integrated out) - used for scoring."""
    row_w = np.ones(len(y)) if row_w is None else row_w
    gi = np.unique(group, return_inverse=True)[1]
    G = gi.max() + 1
    u = np.sqrt(2.0) * sigma * GH_NODES
    eta = (X @ beta)[:, None] + u[None, :]
    ll_row = row_w[:, None] * (y[:, None] * eta - n[:, None] * np.logaddexp(0, eta))
    ll = np.zeros((G, len(u)))
    np.add.at(ll, gi, ll_row)
    lw = ll + np.log(GH_WEIGHTS / np.sqrt(np.pi))[None, :]
    mx = lw.max(axis=1, keepdims=True)
    return (mx[:, 0] + np.log(np.exp(lw - mx).sum(axis=1)))


# Pass-rate random effects: one per team-game PER COMPONENT, correlated across components.
# Tested on 2022-2025 (held-out log-likelihood per team-game): one shared effect -39.121,
# early|late -39.066, early|late|two-min -39.011, early|late trailing|late not trailing|two-min
# -39.000 (best), five effects (two-min split too) -39.022 (worse: too little data per game).
RE_NAMES = ["early", "late_trailing", "late_not_trailing", "two_min"]
_mb = np.arange(NB) % (len(gs.MARGIN_EDGES) + 1)                # 0: <=-9, 1: -8..-1, 2: 0, 3: 1..8, 4: >=9
RE_COMP = np.where(PHASE_OF_BUCKET == 0, 0, np.where(PHASE_OF_BUCKET == 2, 3, np.where(_mb <= 1, 1, 2)))
GRID_PTS = 5               # Gauss-Hermite points per dimension (5^4 = 625 nodes). On fully converged fits, 3, 4, 6
                           # and 7 points were tried: 5 is within 0.01 of 7 on every sd and within 0.03 on every coefficient


def product_grid(D, npts=GRID_PTS):
    """Tensor-product Gauss-Hermite rule for a D-dimensional standard normal: nodes z (K x D) and
    weights summing to 1, so that E[f(z)] ~ sum_k W_k f(sqrt(2) z_k)."""
    import itertools
    x, w = np.polynomial.hermite.hermgauss(npts)
    Z = np.array(list(itertools.product(x, repeat=D)))
    W = np.prod(np.array(list(itertools.product(w, repeat=D))), axis=1) / np.pi ** (D / 2)
    return Z, W


def fit_glmm_mv(X, y, n, group, comp, D, lam, beta0=None, S0=None, gtol=1e-6, maxiter=3000, npts=GRID_PTS):
    """Logistic GLMM with a D-dimensional correlated random effect per group:
        logit p_r = x_r' beta + u_{g(r), c(r)},   u_g ~ N(0, Sigma)  (D x D, unstructured)
    Row r uses component c(r) of its group's effect.

    Fitted by maximising the (ridge-penalised) MARGINAL likelihood directly:
        sum_g log  sum_k W_k prod_{r in g} Bin(y_r | n_r, sigmoid(x_r'beta + (sqrt2 L z_k)_c(r)))
          - 0.5 sum_j lam_j beta_j^2
    with a tensor-product Gauss-Hermite rule (nodes z_k, weights W_k) rotated by the Cholesky
    factor L of Sigma = L L'. The parameters are beta and L (log of its diagonal, so Sigma is
    always positive definite). The exact gradient is the posterior-weighted residual (the
    Fisher identity), so a quasi-Newton optimiser (L-BFGS) can be used.

    Why not EM (the first version)? EM for variance components converges very slowly when a
    random effect is large and each group carries little information about it - exactly the
    two-minute effect. After 80 EM iterations the two-minute sd was 1.06 while the true optimum
    is 1.36, and some bucket intercepts were off by 0.2. L-BFGS reaches the optimum to a gradient
    of ~1e-3, and the answer no longer depends on the starting point (cold vs warm start agree
    to ~3e-4), which matters because the weekly run and the backtest must produce the same model."""
    Z, W = product_grid(D, npts)
    gi = np.unique(group, return_inverse=True)[1]
    o = np.argsort(gi, kind="stable")                  # rows sorted by group: per-group sums by reduceat
    X, y, n, comp, gi = X[o], y[o], n[o], comp[o], gi[o]
    starts = np.r_[0, np.flatnonzero(np.diff(gi)) + 1]
    P = X.shape[1]
    tri = np.tril_indices(D)
    diag = tri[0] == tri[1]
    logW = np.log(W)
    rows_c = [np.where(comp == c)[0] for c in range(D)]

    def unpack(th):
        v = th[P:].copy()
        v[diag] = np.exp(v[diag])
        L = np.zeros((D, D))
        L[tri] = v
        return th[:P], L

    def objective(th):
        b, L = unpack(th)
        U = np.sqrt(2.0) * Z @ L.T                     # K x D nodes on the u scale
        eta = (X @ b)[:, None] + U[:, comp].T          # rows x K
        sp = np.logaddexp(0, eta)
        ll = np.add.reduceat(y[:, None] * eta - n[:, None] * sp, starts, axis=0)    # groups x K
        lw = ll + logW
        mx = lw.max(1, keepdims=True)
        e = np.exp(lw - mx)
        s_ = e.sum(1, keepdims=True)
        obj = -(mx[:, 0] + np.log(s_[:, 0])).sum() + 0.5 * (lam * b * b).sum()
        post = e / s_                                  # posterior weight of each node, per group
        wr = post[gi] * (y[:, None] - n[:, None] * np.exp(eta - sp))     # rows x K
        g_b = -(X.T @ wr.sum(1)) + lam * b
        M = np.sqrt(2.0) * (wr @ Z)                    # d loglik / d L[c(r), d] per row
        GL = np.zeros((D, D))
        for c in range(D):
            GL[c] = -M[rows_c[c]].sum(0)
        g_v = GL[tri]
        g_v[diag] *= L[tri][diag]                      # chain rule for the log-diagonal
        return obj, np.r_[g_b, g_v]

    from scipy.optimize import minimize
    if beta0 is None:
        beta0 = fit_binomial(X, y, n, np.zeros(len(y)), np.ones(len(y)), lam)
    if S0 is None:
        S0 = np.eye(D) * 0.1
    L0 = np.linalg.cholesky(S0)
    v0 = L0[tri].copy()
    v0[diag] = np.log(v0[diag])
    r = minimize(objective, np.r_[beta0, v0], jac=True, method="L-BFGS-B",
                 options={"maxiter": maxiter, "gtol": gtol, "ftol": 1e-13, "maxcor": 30})
    b, L = unpack(r.x)
    return b, L @ L.T


def glmm_loglik_mv(eta_fixed, y, n, group, comp, S, D):
    """Marginal log-likelihood per group with the correlated random effects integrated out."""
    Z, W = product_grid(D)
    gi = np.unique(group, return_inverse=True)[1]
    G = gi.max() + 1
    U = np.sqrt(2.0) * Z @ np.linalg.cholesky(S).T
    eta = eta_fixed[:, None] + U[:, comp].T
    ll = np.zeros((G, len(W)))
    np.add.at(ll, gi, y[:, None] * eta - n[:, None] * np.logaddexp(0, eta))
    lw = ll + np.log(W)[None, :]
    mx = lw.max(axis=1, keepdims=True)
    return mx[:, 0] + np.log(np.exp(lw - mx).sum(axis=1))


# ============================================================================ 3. the three models
PASS_FEATURES = ["adj_proe_off", "adj_proe_oppdef", "off_proe_h8", "qb_epa_db", "qb_changed", "home", "spread",
                 "implied_team_total", "wind", "precip", "tend4", "tend8", "tend20"]
# Chosen by held-out log-likelihood on 2022-2025: the own-tendency features (tend*) helped in every
# season; the opponent's tendency and extra pass-rate-over-expected horizons did not.
TEND_K = 20.0               # shrinkage of the own-tendency features (in units of binomial variance)
QB_K = {"att": 100.0, "tgt": 150.0}   # QB rate shrinkage (pretend league-average dropbacks/attempts)
# A hierarchical in-season league drift term was tested (seasons differ by ~1 point of pass rate):
# no gain beyond noise. It was removed; refitting every week on a rolling window (REFIT) is the
# direct way to let the model follow the current season.
PASS_INTERACT = [("adj_proe_off", 1), ("adj_proe_off", 2), ("off_proe_h8", 1)]   # x phase (late, two_min)


def team_feature_frame(t):
    """Pregame team-game features on a common footing (indoor games have no weather)."""
    return t.with_columns(
        pl.col("is_home").cast(pl.Float64).alias("home"),
        pl.when(pl.col("indoor").fill_null(False)).then(0.0).otherwise(pl.col("wx_wind_mph").fill_null(8.0).clip(0, 35)).alias("wind"),
        pl.when(pl.col("indoor").fill_null(False)).then(0.0).otherwise(pl.col("wx_precip_in").fill_null(0.0).clip(0, 1)).alias("precip"),
        pl.col("qb_changed").cast(pl.Float64).fill_null(0.0))


class Standardizer:
    """Centre and scale features with the TRAINING data's means and sds (missing -> mean)."""

    def __init__(self, df, cols):
        self.cols = cols
        self.mu = {c: float(df[c].mean() or 0.0) for c in cols}
        self.sd = {c: float(df[c].std() or 1.0) or 1.0 for c in cols}

    def __call__(self, df):
        # rounded to 10 decimals: removes last-digit floating-point noise (e.g. a decayed sum computed
        # over a different set of rows differs by 1e-16), which an iterative optimiser can otherwise
        # carry into differences of ~1e-3 in the forecasts. No feature means anything past 4 digits.
        return np.round(np.column_stack([((df[c].fill_null(self.mu[c]).fill_nan(self.mu[c]).to_numpy().astype(float)
                                           - self.mu[c]) / self.sd[c]) for c in self.cols]), 10)


def pass_design(rows, std, which="full"):
    """rows: team-game x bucket. Columns: 15 bucket intercepts, then team features and the
    team-tendency x game-phase interactions (a pass-happy team's tendency fades when the
    script forces everyone to pass)."""
    b = rows["b"].to_numpy()
    D = np.zeros((len(b), NB))
    D[np.arange(len(b)), b] = 1.0
    if which == "bucket":
        return D
    F = std(rows)
    ph = PHASE_OF_BUCKET[b]
    inter = [F[:, std.cols.index(c)] * (ph == p) for c, p in PASS_INTERACT]
    return np.column_stack([D, F] + inter)


def bucket_only_fit(rows):
    return fit_binomial(pass_design(rows, None, "bucket"), rows["y"].to_numpy().astype(float),
                        rows["n"].to_numpy().astype(float), np.zeros(rows.height), np.ones(rows.height), np.full(NB, 1e-4))


def add_tendencies(rows, t, seasons):
    """Own-tendency features: how much MORE (or less) a team passed than this model's situation
    baselines expected, in its earlier games. For each season the baselines come from a fit on
    earlier seasons only. Per team-game: e = actual - expected dropbacks, v = binomial variance;
    feature = decayed sum of e / (decayed sum of v + TEND_K), a one-step empirical-Bayes estimate
    of the team's logit shift, shrunk toward 0 when there is little history."""
    parts = []
    for s in seasons:
        tr = rows.filter(pl.col("season").is_between(max(FIRST_SEASON, s - 3), s - 1))
        te = rows.filter(pl.col("season") == s)
        if te.height == 0 or tr.height == 0:
            continue
        p = sigmoid(pass_design(te, None, "bucket") @ bucket_only_fit(tr))
        n = te["n"].to_numpy().astype(float)
        parts.append(te.select("game_id", "team").with_columns(
            pl.Series("e", te["y"].to_numpy() - n * p), pl.Series("vv", n * p * (1 - p))))
    r = pl.concat(parts).group_by("game_id", "team").agg(pl.col("e").sum(), pl.col("vv").sum())
    t = t.join(r, on=["game_id", "team"], how="left")
    for hl in (4, 8, 20):
        t = decayed_prior(t, "team", "e", "vv", float(hl))
        t = t.with_columns((pl.col("e_team_dec") / (pl.col("vv_team_dec") + TEND_K)).alias(f"tend{hl}")).drop(
            "e_team_dec", "vv_team_dec")
    return t.drop("e", "vv")


def qb_rate_features(t, L):
    """Logit of each QB's decayed, shrunk conversion rates (pretend QB_K league-average trials)."""
    out = []
    for link, num, den in (("att", "pass_attempts_qb_id_dec", "dropbacks_qb_id_dec"),
                           ("tgt", "targets_qb_id_dec", "pass_attempts_qb_id_dec")):
        k = QB_K[link]
        q = ((pl.col(num).fill_null(0) + k * L[link]) / (pl.col(den).fill_null(0) + k)).clip(0.01, 0.99)
        out.append((q.log() - (1 - q).log()).alias(f"qb_{link}"))
    return t.with_columns(out)


REFIT = "week"             # "week": refit before every week on a rolling three-season window ending the week before;
                           # "season": refit once per season on the three previous seasons (the first version)
WINDOW_SEASONS = 3


def training_window(df, s, wk):
    """Rows the model for (season s, week wk) may learn from. Weekly refit: the rolling window
    [(s-3, wk), (s, wk)) - every game finished before this week, back exactly three seasons.
    Season refit (wk None): seasons s-3..s-1."""
    if wk is None:
        return df.filter(pl.col("season").is_between(max(FIRST_SEASON, s - WINDOW_SEASONS), s - 1))
    key = pl.col("season") * 100 + pl.col("week")
    return df.filter((key >= (s - WINDOW_SEASONS) * 100 + wk) & (key < s * 100 + wk) & (pl.col("season") >= FIRST_SEASON))


def fit_season(rows, t, s, wk=None, warm=None):
    """Fit the three GLMMs for season s (and week wk with weekly refit) on its training window.
    `warm` = the previous week's model, used only as the optimiser's starting point (the optimum
    does not depend on it - see fit_glmm_mv)."""
    # fixed row order (with the rounding in Standardizer): the optimiser sees bit-identical input
    # whenever the data are the same, so the leakage test can demand an exact match
    tr = training_window(rows, s, wk).sort("tgk", "b")
    tt = training_window(t, s, wk).filter(pl.col("played") & (pl.col("dropbacks") > 0)
                                          & (pl.col("pass_attempts") > 0)).sort("game_id", "team")
    std = Standardizer(tr.unique("tgk"), PASS_FEATURES)
    X = pass_design(tr, std)
    lam = np.r_[np.full(NB, 1e-4), np.full(X.shape[1] - NB, 1.0)]
    wp = warm["pass"] if warm else None
    bp, Sp = fit_glmm_mv(X, tr["y"].to_numpy().astype(float), tr["n"].to_numpy().astype(float), tr["tgk"].to_numpy(),
                         RE_COMP[tr["b"].to_numpy()], len(RE_NAMES), lam,
                         beta0=wp["beta"] if wp else None, S0=wp["Sigma"] if wp else None)
    model = {"pass": {"beta": bp, "Sigma": Sp, "sigma": float(np.sqrt(Sp[0, 0])), "std": std},
             "n_train": tr["tgk"].n_unique()}
    L = {"att": float(tt["pass_attempts"].sum() / tt["dropbacks"].sum()),
         "tgt": float(tt["targets"].sum() / tt["pass_attempts"].sum())}
    tq = qb_rate_features(tt, L)
    for link, yc, nc in (("att", "pass_attempts", "dropbacks"), ("tgt", "targets", "pass_attempts")):
        stq = Standardizer(tq, [f"qb_{link}"])
        Xq = np.column_stack([np.ones(tq.height), stq(tq)])
        b, sg = fit_glmm(Xq, tq[yc].to_numpy().astype(float), tq[nc].to_numpy().astype(float),
                         np.arange(tq.height), np.array([1e-4, 1.0]),
                         beta0=warm[link]["beta"] if warm else None, sigma0=warm[link]["sigma"] if warm else None)
        model[link] = {"beta": b, "sigma": sg, "std": stq}
    model["L"] = L
    return model


def linear_predictors(model, t, bucket_rows=None):
    """Per team-game: eta for each of the 15 buckets (pass rate) and eta for att / tgt."""
    tq = qb_rate_features(t, model["L"])
    rows = pl.DataFrame({"b": np.tile(np.arange(NB), tq.height)}).with_columns(
        pl.Series("_i", np.repeat(np.arange(tq.height), NB)))
    rows = rows.join(tq.with_row_index("_i").with_columns(pl.col("_i").cast(pl.Int64)), on="_i", how="left").sort("_i", "b")
    eta_p = (pass_design(rows, model["pass"]["std"]) @ model["pass"]["beta"]).reshape(tq.height, NB)
    eta_a = np.column_stack([np.ones(tq.height), model["att"]["std"](tq)]) @ model["att"]["beta"]
    eta_t = np.column_stack([np.ones(tq.height), model["tgt"]["std"](tq)]) @ model["tgt"]["beta"]
    return eta_p, eta_a, eta_t


def marginal_mean(eta, sigma):
    """E[sigmoid(eta + u)] with u ~ N(0, sigma^2), by Gauss-Hermite quadrature: the average rate
    once the game-level random effect is integrated out."""
    u = np.sqrt(2.0) * np.asarray(sigma, dtype=float)[..., None] * GH_NODES      # scalar or per-row sigma
    w = GH_WEIGHTS / np.sqrt(np.pi)
    return (sigmoid(np.asarray(eta)[..., None] + u) * w).sum(-1)


# ============================================================================ 4. simulate volume on Phase 3 games
R_DRAWS = 20                # random-effect + binomial draws per stored Phase 3 game (500 x 20 = 10,000)
PMF_MAX = 100


def load_phase3_sims(seasons):
    """game_id -> (plays per bucket for [home, away], 500 paths), preferring the latest weekly
    upcoming file for games it contains."""
    out = {}
    for s in seasons:
        for name in (f"sims_{s}.npz", f"sims_upcoming_{s}.npz"):          # upcoming file wins
            f = SIM / name
            if f.exists():
                # load each array ONCE (np.load decompresses an array on every access; indexing
                # z["bplays"][i] inside the loop would keep a full copy alive per game)
                with np.load(f) as z:
                    gid, bpl, pl_, sc = z["game_id"], z["bplays"], z["plays"], z["score"]
                for i, g in enumerate(gid):
                    out[str(g)] = (bpl[i], pl_[i], sc[i])
    return out


def simulate_volume(bplays, eta_p, eta_a, eta_t, sig, rng, R=R_DRAWS):
    """bplays: (n, paths, 15) simulated plays per script bucket. For every simulated game draw the
    game's three random effects and the binomial counts:
        dropbacks_b ~ Bin(plays_b, sigmoid(eta_b + u_c(b))),  u ~ N(0, Sigma)  4 correlated effects
        attempts    ~ Bin(dropbacks, sigmoid(eta_a + v)), v ~ N(0, sig_a^2)
        targets     ~ Bin(attempts,  sigmoid(eta_t + w)), w ~ N(0, sig_t^2)"""
    n, P, _ = bplays.shape
    u = rng.standard_normal((n, P, R, sig[0].shape[0])) @ np.linalg.cholesky(sig[0]).T   # correlated effects
    p = sigmoid(eta_p[:, None, None, :] + u[..., RE_COMP])
    db = rng.binomial(np.broadcast_to(bplays[:, :, None, :].astype(np.int64), p.shape), p).sum(-1)
    att = rng.binomial(db, sigmoid(eta_a[:, None, None] + rng.normal(0.0, sig[1], (n, P, R))))
    tgt = rng.binomial(att, sigmoid(eta_t[:, None, None] + rng.normal(0.0, sig[2], (n, P, R))))
    return db, att, tgt


def smooth_pmf(x, h, top=PMF_MAX):
    p = np.bincount(np.clip(x.ravel(), 0, top), minlength=top + 1).astype(float)
    p /= p.sum()
    if h > 0:
        k = np.arange(-int(4 * h) - 1, int(4 * h) + 2)
        w = np.exp(-0.5 * (k / h) ** 2)
        p = np.convolve(p, w / w.sum(), mode="same")
        p /= p.sum()
    return p


PMF_BANDWIDTH = 2.0        # chosen on 2018-2021 by log score (0, 0.75, 1.25, 2, 3, 4 tried; 2-3 best, 3 over-covers)


def prepare(cutoff=None):
    """Build the bucket table and team table. With a cutoff date (leakage test), every drive on or
    after it is deleted and every later team-game's outcomes are blanked, as if it were that day."""
    if cutoff is not None:
        orig = gs.build_drives
        gs.build_drives = lambda: orig().filter(pl.col("gameday") < cutoff)
        try:
            bt = bucket_table()
        finally:
            gs.build_drives = orig
    else:
        bt = bucket_table()
    t = team_table()
    if cutoff is not None:
        late = pl.col("gameday") >= cutoff
        t = t.with_columns([pl.when(late).then(None).otherwise(pl.col(c)).alias(c)
                            for c in ("dropbacks", "pass_attempts", "sacks", "scrambles", "targets", "plays")]
                           + [pl.when(late).then(False).otherwise(pl.col("played")).alias("played")])
        t = team_table_recompute(t)
    t = team_feature_frame(t)
    rows = bt.join(t, on=["game_id", "team"], how="inner").filter(pl.col("n") > 0)
    seasons_all = sorted(t["season"].unique().to_list())
    t = add_tendencies(rows, t, [s for s in seasons_all if s > FIRST_SEASON])
    rows = bt.join(t, on=["game_id", "team"], how="inner").filter(pl.col("n") > 0).with_columns(
        (pl.col("game_id") + "_" + pl.col("team")).alias("tgk"))
    return bt, t, rows


BUCKET_CHECK = []          # per-situation calibration data, collected during run() for the report


def week_inputs(model, tw, rows_w):
    """Linear predictors for the team-games of one week, and the same for their bucket rows."""
    ep, ea, et = linear_predictors(model, tw)
    idx = {k: i for i, k in enumerate((tw["game_id"] + "_" + tw["team"]).to_list())}
    ri = np.array([idx[k] for k in rows_w["tgk"].to_list()], dtype=np.int64)
    return ep, ea, et, ep[ri, rows_w["b"].to_numpy()] if len(ri) else np.zeros(0)


def model_params(model):
    p = {k: {"beta": model[k]["beta"].round(4).tolist()} for k in ("pass", "att", "tgt")}
    p["pass"]["Sigma"] = model["pass"]["Sigma"].round(5).tolist()
    p["pass"]["re_components"] = RE_NAMES
    p["att"]["sigma"] = round(model["att"]["sigma"], 4)
    p["tgt"]["sigma"] = round(model["tgt"]["sigma"], 4)
    p["pass"]["features"] = BUCKET_NAMES + PASS_FEATURES + [f"{c}_x_{gs.PHASES[p_]}" for c, p_ in PASS_INTERACT]
    p["n_train_team_games"] = int(model["n_train"])
    return p


WORKERS = max(1, (os.cpu_count() or 2) - 1)   # seasons fitted in parallel processes on a full run (--workers)


def _season_worker(args):
    """One season in a separate process (each season's weekly fits only depend on data, not on
    other seasons, so seasons are independent jobs). Returns that season's results."""
    s, upcoming_only, keep, refit, only_week, data = args
    BUCKET_CHECK.clear()
    out, store, params = _run_serial([s], upcoming_only, keep, True, data, refit, only_week)
    return s, out, store, params, list(BUCKET_CHECK)


def run(seasons, upcoming_only=False, keep=True, quiet=False, data=None, refit=None, only_week=None, workers=None):
    """Predict every team-game of `seasons`, one process per season when there are several
    (results are identical to running them one after another: same data, same seeds)."""
    workers = WORKERS if workers is None else workers
    data = data if data is not None else prepare()
    if len(seasons) < 2 or workers < 2:
        return _run_serial(seasons, upcoming_only, keep, quiet, data, refit, only_week)
    import concurrent.futures as cf
    import multiprocessing as mp
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                  # one thread per process: no oversubscription
    outs, store, params = [], {}, {}
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=min(workers, len(seasons)), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_season_worker, (s, upcoming_only, keep, refit, only_week, data)) for s in seasons]
        for f in cf.as_completed(futs):
            s, out, st, par, bc = f.result()
            outs.append(out); store.update(st); params.update(par); BUCKET_CHECK.extend(bc)
            if not quiet:
                print(f"  season {s} done  ({time.time() - t0:.0f}s)", flush=True)
    outs = [o for o in outs if o.height]
    return (pl.concat(outs, how="diagonal_relaxed") if outs else pl.DataFrame()), store, params


def _run_serial(seasons, upcoming_only=False, keep=True, quiet=False, data=None, refit=None, only_week=None, upto_week=None):
    """Predict every team-game of `seasons`. The model used for a week is fitted only on games
    finished before that week (weekly refit) or before that season (season refit). The weekly run
    (--upcoming) calls exactly this function for the upcoming week, so it reproduces the backtest."""
    refit = refit or REFIT
    bt, t, rows = data if data is not None else prepare()
    sims = load_phase3_sims(seasons)
    out_rows, store, params = [], {}, {}
    t0 = time.time()
    for s in seasons:
        ts = t.filter((pl.col("season") == s) & pl.col("game_id").is_in(list(sims.keys())))
        if upcoming_only:
            ts = ts.filter(~pl.col("played"))
        if only_week is not None:
            ts = ts.filter(pl.col("week") == only_week)
        if upto_week is not None:
            ts = ts.filter(pl.col("week") <= upto_week)
        if ts.height == 0:
            continue
        model = None
        for wk in sorted(ts["week"].unique().to_list()):
            if model is None or refit == "week":
                model = fit_season(rows, t, s, wk if refit == "week" else None, warm=model)
                params[f"{s}-{wk:02d}" if refit == "week" else str(s)] = model_params(model)
            tw = ts.filter(pl.col("week") == wk)
            rw = rows.filter((pl.col("season") == s) & (pl.col("week") == wk)
                             & pl.col("tgk").is_in((tw["game_id"] + "_" + tw["team"]).implode()))
            ep, ea, et, r_eta = week_inputs(model, tw, rw)
            if not upcoming_only and rw.height:
                # per-situation check: predicted dropbacks given the ACTUAL plays in each situation
                comp = RE_COMP[rw["b"].to_numpy()]
                sdc = np.sqrt(np.diag(model["pass"]["Sigma"]))[comp]
                p_ = marginal_mean(r_eta, sdc)
                u = np.sqrt(2.0) * sdc[:, None] * GH_NODES[None, :]
                p2 = (sigmoid(r_eta[:, None] + u) ** 2 * (GH_WEIGHTS / np.sqrt(np.pi))).sum(1)
                n_ = rw["n"].to_numpy().astype(float)
                BUCKET_CHECK.append(pl.DataFrame({"season": rw["season"], "b": rw["b"], "n": n_, "y": rw["y"].to_numpy().astype(float),
                                                  "mu": n_ * p_, "var": n_ * p_ * (1 - p_) + n_ ** 2 * (p2 - p_ ** 2)}))
            bp = np.stack([sims[g][0][:, 0 if h else 1, :] for g, h in zip(tw["game_id"].to_list(), tw["is_home"].to_list())])
            rng = np.random.default_rng(s * 1000 + wk)
            sig = (model["pass"]["Sigma"], model["att"]["sigma"], model["tgt"]["sigma"])
            db, att, tgt = simulate_volume(bp, ep, ea, et, sig, rng)
            for j in range(tw.height):
                out_rows.append({
                    "game_id": tw["game_id"][j], "season": s, "week": wk, "team": tw["team"][j],
                    "opponent": tw["opponent"][j], "played": bool(tw["played"][j]),
                    "pass_rate_neutral": float(marginal_mean(ep[j, 2], model["pass"]["sigma"])),   # early, tied
                    "dropbacks_mean": float(db[j].mean()), "dropbacks_sd": float(db[j].std()),
                    "attempts_mean": float(att[j].mean()), "attempts_sd": float(att[j].std()),
                    "targets_mean": float(tgt[j].mean()), "targets_sd": float(tgt[j].std()),
                    "dropbacks_pmf": smooth_pmf(db[j], PMF_BANDWIDTH).astype(np.float32).tolist(),
                    "attempts_pmf": smooth_pmf(att[j], PMF_BANDWIDTH).astype(np.float32).tolist(),
                    "targets_pmf": smooth_pmf(tgt[j], PMF_BANDWIDTH).astype(np.float32).tolist(),
                })
            if keep:
                st = store.setdefault(s, {"key": [], "dropbacks": [], "attempts": [], "targets": []})
                st["key"] += (tw["game_id"] + "_" + tw["team"]).to_list()
                st["dropbacks"].append(db[:, :, 0].astype(np.int16)); st["attempts"].append(att[:, :, 0].astype(np.int16))
                st["targets"].append(tgt[:, :, 0].astype(np.int16))
            if not quiet:
                print(f"\r  {s} week {wk:>2}: {tw.height} team-games  ({time.time() - t0:.0f}s)", end="", flush=True)
    if not quiet:
        print()
    return pl.DataFrame(out_rows), store, params


# ============================================================================ 5. validation
def validate(out, tune=(2018, 2021)):
    log("\n== validation (each team-game predicted with models fitted only on earlier data) ==")
    log(f"   tuning seasons {tune[0]}-{tune[1]}; held-out = everything after")
    tg = pl.read_parquet(FEAT / "team_games.parquet").select(
        "game_id", "team", "dropbacks", "pass_attempts", "targets", "adj_dropbacks_pred", "adj_targets_pred", "adj_proe_pred")
    p3 = pl.read_parquet(SIM / "team_game_sims.parquet").select("game_id", "team", pl.col("dropbacks_pmf").alias("p3_pmf"))
    j = out.filter(pl.col("played")).join(tg, on=["game_id", "team"]).join(p3, on=["game_id", "team"], how="left")
    j = j.filter(pl.col("dropbacks").is_not_null() & pl.col("adj_dropbacks_pred").is_not_null())
    tun = j.filter(pl.col("season").is_between(*tune))
    for metric, actual, ridge in (("dropbacks", "dropbacks", "adj_dropbacks_pred"), ("attempts", "pass_attempts", None),
                                  ("targets", "targets", "adj_targets_pred")):
        log(f"\n-- {metric} per team-game --")
        ms_t = tun[f"{metric}_mean"].to_numpy()
        r_sim = gs.fit_dispersion(tun[actual].to_numpy() - ms_t, ms_t)
        sd_sim = float(np.std(tun[actual].to_numpy() - ms_t))
        if ridge:
            mr_t = tun[ridge].to_numpy()
            r_r = gs.fit_dispersion(tun[actual].to_numpy() - mr_t, mr_t)
            sd_r = float(np.std(tun[actual].to_numpy() - mr_t))
        for label, part in (("held-out", j.filter(pl.col("season") > tune[1])), ("tuning", tun)):
            y = part[actual].to_numpy()
            ms = part[f"{metric}_mean"].to_numpy()
            cands = {"PHASE 4 (script sim + pass model)": np.array(part[f"{metric}_pmf"].to_list())}
            if metric == "dropbacks":
                pp = part.filter(pl.col("p3_pmf").is_not_null())
                if pp.height == part.height:
                    cands["Phase 3 alone (league-average passing)"] = np.array(part["p3_pmf"].to_list())[:, :PMF_MAX + 1]
            cands["same mean, normal shape"] = gs.disc_normal(ms, np.full(len(ms), sd_sim), top=PMF_MAX)
            cands["same mean, neg. binomial"] = gs.negbin_pmf(ms, r_sim, top=PMF_MAX)
            if ridge:
                mr = part[ridge].to_numpy()
                cands["ridge mean, neg. binomial"] = gs.negbin_pmf(mr, r_r, top=PMF_MAX)
                cands["ridge mean, normal"] = gs.disc_normal(mr, np.full(len(mr), sd_r), top=PMF_MAX)
            log(f"   {label} ({part.height:,} team-games)")
            log(f"     {'forecast':40s} {'log score':>9s} {'RPS':>7s} {'MAE':>6s} {'bias':>6s} {'80% cover':>9s}")
            for name, P in cands.items():
                P = P / P.sum(axis=1, keepdims=True)
                sc = gs.score_pmfs(P, y)
                log(f"     {name:40s} {sc['log_score']:9.4f} {sc['rps']:7.4f} {sc['mae']:6.3f} {sc['bias']:+6.2f} {sc['cover80']:9.3f}")
            sc = gs.score_pmfs(cands["PHASE 4 (script sim + pass model)"], y)
            log("     PIT by decile (each ~0.100): " + " ".join(f"{v:.3f}" for v in sc["pit"]))
    if BUCKET_CHECK:
        bc = pl.concat(BUCKET_CHECK).filter(pl.col("season") > tune[1])
        log("\n-- held-out pass rate by situation, given the actual plays in each (tests the pass-rate model alone) --")
        log(f"   {'situation':16s} {'plays':>8s} {'predicted':>9s} {'actual':>7s} {'z':>6s}")
        for b in range(NB):
            x = bc.filter(pl.col("b") == b)
            z = (x["y"].sum() - x["mu"].sum()) / np.sqrt(x["var"].sum())
            log(f"   {BUCKET_NAMES[b]:16s} {x['n'].sum():8.0f} {x['mu'].sum() / x['n'].sum():9.3f} {x['y'].sum() / x['n'].sum():7.3f} {z:+6.2f}")
        log("   (|z| above ~2.5 in more than one situation would mean a situation is mis-modelled)")
    # calibration by team pass tendency: are pass-happy teams' volumes right?
    ho = j.filter(pl.col("season") > tune[1])
    q = ho.with_columns(((pl.col("adj_proe_pred").rank("ordinal") - 1) * 5 // pl.len()).cast(pl.Int32).alias("qq")).group_by("qq").agg(
        pl.col("adj_proe_pred").mean(), pl.col("dropbacks_mean").mean(), pl.col("dropbacks").mean(),
        pl.col("targets_mean").mean(), pl.col("targets").mean()).sort("qq")
    log("\n-- held-out calibration by team pass tendency (fifths of adj_proe_pred): predicted / actual --")
    for r in q.iter_rows(named=True):
        log(f"   PROE {r['adj_proe_pred']:+.3f}:  dropbacks {r['dropbacks_mean']:.1f} / {r['dropbacks']:.1f}   targets {r['targets_mean']:.1f} / {r['targets']:.1f}")
    return j


def leakage_test(season, week):
    """Predict one week twice: with all data, and with every outcome on or after that week deleted.
    Same random seeds, so any difference = information from the future."""
    log(f"\n== leakage test: {season} week {week} ==")
    games = pl.read_parquet(FEAT / "games.parquet")
    cutoff = games.filter((pl.col("season") == season) & (pl.col("week") == week))["gameday"].min()
    full, _, _ = _run_serial([season], keep=False, quiet=True, data=prepare(), only_week=week)
    trunc, _, _ = _run_serial([season], keep=False, quiet=True, data=prepare(cutoff), only_week=week)
    a = full.filter(pl.col("week") == week).sort("game_id", "team")
    b = trunc.filter(pl.col("week") == week).sort("game_id", "team")
    cols = ["dropbacks_mean", "dropbacks_sd", "attempts_mean", "targets_mean", "targets_sd", "pass_rate_neutral"]
    diff = max(float((a[c] - b[c]).abs().max()) for c in cols) if a.height == b.height else float("inf")
    ok = a.height == b.height and a.height > 0 and diff < 1e-9
    log(f"  {a.height} team-games, max difference across {len(cols)} outputs = {diff:.2e}  ->  {'PASSED' if ok else 'FAILED'}")
    return ok


def equivalence_test(season, week):
    """Does the weekly run reproduce the backtest? Predict one week two ways:
      backtest:   the full-history run - weekly fits chained through the season, each one
                  starting the optimiser from the previous week's fit;
      weekly run: what --upcoming does on that day - every outcome from that week on deleted,
                  ONE cold fit for that week.
    Same random seeds, so the only possible difference is where the optimiser started; the
    fitted model is the same optimum, so the forecasts must agree to well under 0.01."""
    log(f"\n== equivalence test (weekly run vs backtest): {season} week {week} ==")
    games = pl.read_parquet(FEAT / "games.parquet")
    cutoff = games.filter((pl.col("season") == season) & (pl.col("week") == week))["gameday"].min()
    a, _, _ = _run_serial([season], keep=False, quiet=True, data=prepare(), upto_week=week)
    b, _, _ = _run_serial([season], keep=False, quiet=True, data=prepare(cutoff), only_week=week)
    a = a.filter(pl.col("week") == week).sort("game_id", "team")
    b = b.sort("game_id", "team")
    cols = ["dropbacks_mean", "dropbacks_sd", "attempts_mean", "targets_mean", "targets_sd", "pass_rate_neutral"]
    if a.height != b.height or a.height == 0:
        log("  different games -> FAILED")
        return False
    diffs = {c: float((a[c] - b[c]).abs().max()) for c in cols}
    for c, v in diffs.items():
        log(f"  {c:18s} max difference {v:.5f}")
    ok = max(diffs.values()) < 0.01
    log(f"  {a.height} team-games -> {'PASSED' if ok else 'FAILED'} (tolerance 0.01)")
    return ok


# ============================================================================ main
def save_store(store, prefix):
    OUT.mkdir(parents=True, exist_ok=True)
    for s, st in store.items():
        np.savez_compressed(OUT / f"{prefix}{s}.npz", key=np.array(st["key"]),
                            dropbacks=np.concatenate(st["dropbacks"]), attempts=np.concatenate(st["attempts"]),
                            targets=np.concatenate(st["targets"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upcoming", action="store_true", help="only the upcoming games (weekly use)")
    ap.add_argument("--leakage-test", type=str, default=None, metavar="SEASON-WEEK", help="e.g. 2025-9")
    ap.add_argument("--workers", type=int, default=WORKERS, help="parallel processes for a full run (default: cores - 1)")
    ap.add_argument("--equivalence-test", type=str, default=None, metavar="SEASON-WEEK",
                    help="check the weekly run reproduces the backtest for that week, e.g. 2026-13")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.equivalence_test:
        s_, w_ = (int(x) for x in args.equivalence_test.split("-"))
        ok = equivalence_test(s_, w_)
        (OUT / "equivalence_test.txt").write_text("\n".join(LOG), encoding="utf-8")
        raise SystemExit(0 if ok else 1)
    if args.leakage_test:
        s_, w_ = (int(x) for x in args.leakage_test.split("-"))
        ok = leakage_test(s_, w_)
        (OUT / "leakage_test.txt").write_text("\n".join(LOG), encoding="utf-8")
        raise SystemExit(0 if ok else 1)
    games = pl.read_parquet(FEAT / "games.parquet")
    last = int(games["season"].max())
    t0 = time.time()
    if args.upcoming:
        log("== pass volume for upcoming games ==")
        out, store, _ = run([last], upcoming_only=True)
        path = OUT / "team_volume.parquet"
        if path.exists():
            old = pl.read_parquet(path)
            keys = (out["game_id"] + "_" + out["team"]).implode()
            out = pl.concat([old.filter(~(pl.col("game_id") + "_" + pl.col("team")).is_in(keys)), out], how="diagonal_relaxed")
        out.sort("season", "week", "game_id", "team").write_parquet(path, compression="zstd")
        save_store(store, "volume_sims_upcoming_")
        up = out.filter(~pl.col("played") & (pl.col("season") == last))
        with pl.Config(tbl_rows=-1, tbl_width_chars=160):
            log(str(up.select("game_id", "team", "pass_rate_neutral", "dropbacks_mean", "dropbacks_sd", "attempts_mean",
                              "targets_mean", "targets_sd").with_columns(pl.col(pl.Float64).round(2))))
        log(f"  ({time.time() - t0:.0f}s)")
        (OUT / "upcoming_report.txt").write_text("\n".join(LOG), encoding="utf-8")
        return
    seasons = list(range(FIRST_SEASON + 1, last + 1))
    log(f"== pass volume, seasons {seasons[0]}-{seasons[-1]} ==")
    out, store, params = run(seasons, workers=args.workers)
    out.sort("season", "week", "game_id", "team").write_parquet(OUT / "team_volume.parquet", compression="zstd")
    save_store(store, "volume_sims_")
    (OUT / "volume_params.json").write_text(json.dumps({str(k): v for k, v in params.items()}, indent=1), encoding="utf-8")
    log(f"  {out.height:,} team-games  ({time.time() - t0:.0f}s)")
    lastk = max(params)                                  # the most recent fit (latest week)
    p = params[lastk]["pass"]
    Sg = np.array(p["Sigma"])
    sd = np.sqrt(np.diag(Sg))
    win = (f"refit weekly; latest fit {lastk}, trained on the {params[lastk]['n_train_team_games']:,} team-games of the three seasons before it"
           if "-" in lastk else f"trained on {last - 3}-{last - 1}")
    log(f"\n-- {last} pass-rate model ({win}) --")
    log("   random effects per team-game (logit sd): " + ", ".join(f"{nm} {v:.3f}" for nm, v in zip(RE_NAMES, sd)))
    C = Sg / np.outer(sd, sd)
    log("   their correlations: " + ", ".join(f"{RE_NAMES[i]}~{RE_NAMES[j]} {C[i, j]:+.2f}"
                                             for i in range(len(sd)) for j in range(i + 1, len(sd))))
    for nm, v in zip(p["features"], p["beta"]):
        log(f"   {nm:26s} {v:+.3f}" + ("   (baseline pass rate %.3f)" % sigmoid(v) if nm in BUCKET_NAMES else ""))
    for link, lab in (("att", "attempts per dropback"), ("tgt", "targets per attempt")):
        log(f"   {lab}: intercept {params[lastk][link]['beta'][0]:+.3f}, QB rate coefficient {params[lastk][link]['beta'][1]:+.3f}"
            f" per sd, random effect sd {params[lastk][link]['sigma']:.3f}")
    validate(out)
    (OUT / "validation_report.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
