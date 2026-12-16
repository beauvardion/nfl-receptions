# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 8: PICKS (model + market -> bets), BACKTESTED
#
#  WHAT IT DOES
#    Phase 7 gives every receiver a full receptions distribution. The betting market gives
#    its own price. Phase 7 showed the market is sharper on its own but our forecast still
#    carries information it lacks. This script:
#
#    1. BLENDS the two into one calibrated probability of the over, per prop:
#           logit P(over) = a + b * logit(market) + c * [logit(model) - logit(market)]
#       a Bayesian logistic regression whose prior is "trust the market" (a=0, b=1, c=0);
#       the data move it only as far as the evidence supports. It is refitted EVERY WEEK on
#       all props settled before that week (expanding window), so the backtest is the weekly
#       process run again. a < 0 learns the market's over bias; c is how much of our
#       disagreement with the market to keep.
#    2. Carries the blend to every line (a book offering 4.5 when the consensus is 5.5):
#       the whole receptions distribution is tilted by the same amount on the log-odds scale
#       (a proportional-odds shift), so P(over) stays consistent across lines.
#    3. Prices every offer at every book you can bet: expected value per $1,
#          EV = P(win) x (decimal odds - 1) - P(lose)        (a push returns the stake)
#       and picks the best side and book for each prop.
#    4. Bets when EV >= MIN_EV, staked by fractional Kelly on the blended probability, with
#       a cap per bet (and optionally per week).
#    5. Validation on held-out seasons: log loss against the market, calibration, ROI with
#       week-block bootstrap intervals, baselines (bet every under; market recalibration
#       without our model), bankroll paths, and a leakage and an equivalence test.
#
#  KNOWN CAVEATS (read before betting)
#    - Odds history is short (2024 to now) and only the game-day morning snapshot exists, so
#      there is no closing-line-value check yet (Phase 9).
#    - Every forecast (history and upcoming) uses the PROJECTED starting QB: the depth chart
#      the day before, skipping QBs ruled Out/Doubtful (build_features.py). For late news,
#      put the starter in data/reference/qb_overrides.csv and re-run. The report shows
#      results with and without games where the projected starter changed.
#    - Prop limits are small and "best price" needs accounts at every book: set BOOKS to the
#      books you actually use.
#
#  RUN (after model_receptions.py, and after collect_live_odds.py for upcoming picks)
#    .venv\Scripts\python.exe model_picks.py                full backtest + upcoming picks
#    .venv\Scripts\python.exe model_picks.py --upcoming     upcoming picks only (games not yet started)
#    .venv\Scripts\python.exe model_picks.py --leakage-test 2025-9
#    .venv\Scripts\python.exe model_picks.py --equivalence-test 2026-12
#
#  OUTPUT (data/picks/)
#    picks_backtest.parquet   every prop: model, market and blended P(over), best offer, EV,
#                             bet or not, stake, result, profit
#    upcoming_picks.csv       this week's props with odds: best offer, EV, bet or not, stake
#    upcoming_board.json      every upcoming forecast + every book's price (load it in the simulator)
#    picks_params.json, validation_report.txt, leakage_test.txt, equivalence_test.txt
# =============================================================================

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
ODDS = HERE / "data" / "clean" / "odds"
REC = HERE / "data" / "receptions"
FEAT = HERE / "data" / "features"
OUT = HERE / "data" / "picks"

# ---- betting settings (change these to match how you bet)
BOOKS = None                 # None = every book in the odds feed; or e.g. ["draftkings", "fanduel"]
ALT_LINES = False            # also bet a book's line when it differs from the consensus line
                             # (tested: no better than the consensus line; off by default)
MIN_EV = 0.03                # bet when expected value per $1 is at least 3%
KELLY_FRACTION = 0.25        # quarter Kelly
MAX_STAKE = 0.03             # at most 3% of bankroll on one bet
MAX_WEEK = None              # no cap on the week's total (set e.g. 0.25 to cap it)
# ---- blend settings (chosen on 2024; 2025 onward is held out)
PRIOR_LAMBDA = 10.0          # prior strength pulling (a, b, c) toward (0, 1, 0)
HELD_FROM = 2025
K = 41
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ============================================================================ 1. data
def _lg(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def load_props(cutoff=None, snapshot="hist_morning", con=None):
    """One row per prop (player-game) with the market consensus at the morning snapshot, the
    Phase 7 forecast made before inactives (if he plays), and the result. Props where the
    player sat are kept for upcoming games but never bet in history (refunded)."""
    if con is None:
        con = pl.read_parquet(ODDS / "receptions_odds_consensus.parquet").filter(pl.col("snapshot") == snapshot)
    rec = pl.read_parquet(REC / "player_receptions.parquet").filter(pl.col("mode") == "B").select(
        "game_id", "gsis_id", "pmf", "rec_mean", "rec_sd", "targets_mean", "catch_prob", "p_avail", "rs", "played",
        pl.col("receptions").alias("y"))
    qb = pl.read_parquet(FEAT / "player_games.parquet").select("game_id", "gsis_id", "qb_changed")
    d = (con.join(rec, on=["game_id", "gsis_id"], how="inner").join(qb, on=["game_id", "gsis_id"], how="left")
         .with_columns((pl.col("season") * 100 + pl.col("week")).alias("key"),
                       pl.col("qb_changed").fill_null(False)))
    if cutoff is not None:
        ck = cutoff[0] * 100 + cutoff[1]
        d = d.filter(pl.col("key") <= ck).with_columns(
            pl.when(pl.col("key") == ck).then(None).otherwise(pl.col("y")).alias("y"),
            pl.when(pl.col("key") == ck).then(None).otherwise(pl.col("played")).alias("played"))
    d = d.sort("key", "game_id", "gsis_id")
    P = np.vstack([np.asarray(v, float)[:K] for v in d["pmf"].to_list()]) if d.height else np.zeros((0, K))
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    S = np.clip(1 - np.cumsum(P, 1), 0, 1)            # S[:, k] = P(R > k)
    L = d["line"].to_numpy()
    p_model = _p_over(S, np.arange(d.height), L)[0]
    y = d["y"].to_numpy().astype(float) if d.height else np.zeros(0)
    o = np.where(np.isnan(y), np.nan, np.where(y > L, 1.0, np.where(y < L, 0.0, np.nan)))
    d = d.with_columns(pl.Series("p_model", p_model), pl.Series("o", o))
    return d, S


def load_offers(d, snapshot="hist_morning"):
    """Every book's line and prices for the props in d."""
    lng = pl.read_parquet(ODDS / "receptions_odds_long.parquet").filter(pl.col("market") == "player_receptions")
    if isinstance(snapshot, str):
        lng = lng.filter(pl.col("snapshot") == snapshot)
    else:                                   # live: each prop's own latest snapshot
        lng = lng.join(snapshot, on=["game_id", "gsis_id", "snapshot"], how="inner")
    lng = lng.select("game_id", "gsis_id", "bookmaker", "line", "over_decimal", "under_decimal").drop_nulls(
        ["over_decimal", "under_decimal"])
    if BOOKS:
        lng = lng.filter(pl.col("bookmaker").is_in(BOOKS))
    idx = d.select("game_id", "gsis_id", pl.col("line").alias("cline")).with_row_index("i")
    off = lng.join(idx, on=["game_id", "gsis_id"], how="inner")
    if not ALT_LINES:
        off = off.filter((pl.col("line") - pl.col("cline")).abs() < 1e-9)
    return off.sort("i", "bookmaker", "line")


def _p_over(S, i, L):
    """P(over), P(under), P(push) at line L from survival probabilities S (rows i).
    Over and under are conditional on no push for the model column p_model (x.5 lines)."""
    L = np.asarray(L, float)
    isint = np.abs(L - np.round(L)) < 1e-9
    k = np.clip(np.floor(L).astype(int), 0, K - 1)
    kr = np.clip(np.round(L).astype(int), 0, K - 1)
    pO = np.where(isint, S[i, kr], S[i, k])
    pU = np.where(isint, np.where(kr > 0, 1 - S[i, np.maximum(kr - 1, 0)], 0.0), 1 - S[i, k])
    pP = np.clip(1 - pO - pU, 0, 1)
    return pO / np.maximum(1 - pP, 1e-12), pO, pU, pP


# ============================================================================ 2. the blend
def design(d):
    lm = _lg(d["p_over_power"].to_numpy())
    lo = _lg(d["p_model"].to_numpy())
    return np.column_stack([np.ones(d.height), lm, lo - lm])


PRIOR = np.array([0.0, 1.0, 0.0])


def fit_blend(X, o, lam=PRIOR_LAMBDA):
    """MAP of the logistic blend with a N(prior, 1/lam) prior on every coefficient."""
    if len(o) == 0:
        return PRIOR.copy()

    def f(b):
        e = X @ b
        r = b - PRIOR
        return -(o * e - np.logaddexp(0, e)).sum() + lam * (r ** 2).sum() / 2, -(X.T @ (o - expit(e))) + lam * r
    return minimize(f, PRIOR.copy(), jac=True, method="L-BFGS-B", options={"gtol": 1e-9, "maxiter": 1000}).x


def training_mask(d, key):
    """Settled props before this week: he played and it was not a push."""
    return ((d["key"].to_numpy() < key) & d["played"].fill_null(False).to_numpy() & np.isfinite(d["o"].to_numpy()))


# ============================================================================ 3. pricing every offer
def price_week(d, S, off, rows, b):
    """Blended probabilities, the best offer per prop, EV and stakes for the props in rows."""
    X = design(d)
    pb = expit(X[rows] @ b)                                 # blended P(over) at the consensus line
    kc = np.clip(np.floor(d["line"].to_numpy()[rows]).astype(int), 0, K - 1)
    delta = _lg(pb) - _lg(S[rows, kc])                      # the tilt, on the log-odds scale
    St = expit(_lg(S[rows]) + delta[:, None])               # tilted survival function, every line
    pos = {int(r): j for j, r in enumerate(rows)}
    o_ = off.filter(pl.col("i").is_in(rows.tolist()))
    best = {}
    if o_.height:
        j = np.array([pos[int(v)] for v in o_["i"].to_numpy()])
        _, pO, pU, pP = _p_over(St, j, o_["line"].to_numpy())
        dO, dU = o_["over_decimal"].to_numpy(), o_["under_decimal"].to_numpy()
        evO = pO * (dO - 1) - (1 - pO - pP)
        evU = pU * (dU - 1) - (1 - pU - pP)
        for n, (ii, bk, ln) in enumerate(zip(o_["i"].to_numpy(), o_["bookmaker"].to_list(), o_["line"].to_numpy())):
            for side, ev, dec, pw in (("over", evO[n], dO[n], pO[n]), ("under", evU[n], dU[n], pU[n])):
                cur = best.get(int(ii))
                if cur is None or ev > cur[0] + 1e-12 or (abs(ev - cur[0]) <= 1e-12 and (bk, side) < (cur[3], cur[1])):
                    best[int(ii)] = (float(ev), side, float(dec), bk, float(ln), float(pw), float(pP[n]))
    out = []
    for jj, ii in enumerate(rows):
        bst = best.get(int(ii))
        rec = {"i": int(ii), "p_blend": float(pb[jj])}
        if bst:
            ev, side, dec, bk, ln, pw, pp = bst
            kel = max(0.0, (pw * (dec - 1) - (1 - pw - pp)) / (dec - 1)) if dec > 1 else 0.0
            rec.update({"side": side, "book": bk, "bet_line": ln, "decimal": dec, "p_win": pw, "p_push": pp,
                        "ev": ev, "kelly": kel})
        out.append(rec)
    return out


def stake_week(recs):
    """Fractional Kelly, capped per bet, then scaled down if the week's total is too big.
    Stakes are fractions of the bankroll at the start of the week."""
    st = np.array([min(KELLY_FRACTION * r.get("kelly", 0.0), MAX_STAKE) if r.get("ev", -1) >= MIN_EV else 0.0 for r in recs])
    tot = st.sum()
    if MAX_WEEK is not None and tot > MAX_WEEK:
        st *= MAX_WEEK / tot
    for r, s in zip(recs, st):
        r["bet"] = bool(s > 0)
        r["stake"] = float(s)
    return recs


# ============================================================================ 4. walk-forward run
def _run(d, S, off, keys, quiet=False):
    keyarr = d["key"].to_numpy()
    o = d["o"].to_numpy()
    X = design(d)
    recs, params = [], {}
    t0 = time.time()
    for k in keys:
        tr = training_mask(d, k)
        b = fit_blend(X[tr], o[tr])
        params[str(k)] = {"a": round(float(b[0]), 5), "b": round(float(b[1]), 5), "c": round(float(b[2]), 5), "n_train": int(tr.sum())}
        rows = np.flatnonzero(keyarr == k)
        if len(rows):
            recs += stake_week(price_week(d, S, off, rows, b))
        if not quiet:
            print(f"\r  week {k}  ({time.time() - t0:.0f}s)", end="", flush=True)
    if not quiet:
        print()
    if not recs:
        return pl.DataFrame(), params
    R = pl.DataFrame(recs, infer_schema_length=None)
    base = d.with_row_index("i").select(
        "i", "key", "season", "week", "game_id", "gsis_id", "player", "position", "player_team", "opponent", "line",
        "n_books", "p_over_power", "p_model", "rec_mean", "targets_mean", "catch_prob", "p_avail", "rs", "played", "y",
        "o", "qb_changed", "best_over_decimal", "best_under_decimal")
    R = base.join(R, on="i", how="inner")
    y = R["y"].to_numpy().astype(float)
    bl = R["bet_line"].fill_null(np.nan).to_numpy().astype(float)
    side = R["side"].fill_null("").to_numpy()
    dec = R["decimal"].fill_null(np.nan).to_numpy().astype(float)
    won = np.where(side == "over", y > bl, np.where(side == "under", y < bl, False))
    push = y == bl
    void = ~R["played"].fill_null(False).to_numpy()
    units = np.where(void | push | np.isnan(y), 0.0, np.where(won, dec - 1, -1.0))
    res = np.where(np.isnan(y) & ~void, "pending", np.where(void, "void", np.where(push, "push", np.where(won, "won", "lost"))))
    return R.with_columns(pl.Series("units", units), pl.Series("result", res)), params


# ============================================================================ 5. validation
def _boot(units, weeks, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    uw = np.unique(weeks)
    tot = np.array([units[weeks == w].sum() for w in uw])
    cnt = np.array([(weeks == w).sum() for w in uw])
    r = []
    for _ in range(B):
        j = rng.integers(0, len(uw), len(uw))
        r.append(tot[j].sum() / max(cnt[j].sum(), 1))
    return np.percentile(r, [5, 95])


def _bank(R, frac=KELLY_FRACTION, flat=None):
    bank, peak, mdd = 1.0, 1.0, 0.0
    for k in sorted(R["key"].unique().to_list()):
        q = R.filter((pl.col("key") == k) & pl.col("bet"))
        if q.height == 0:
            continue
        st = (np.full(q.height, flat) if flat else q["stake"].to_numpy()) * bank
        u = q["units"].to_numpy()
        bank += (st * u).sum()
        peak = max(peak, bank)
        mdd = max(mdd, 1 - bank / peak)
    return bank, mdd


def validate(R, params):
    log("=" * 78)
    log("PHASE 8 VALIDATION - picks against the market (walk-forward, refit weekly)")
    log(f"settings chosen on 2024; {HELD_FROM} onward held out. Books: {'all' if not BOOKS else ', '.join(BOOKS)}; "
        f"{'any line' if ALT_LINES else 'consensus line'}; bet when EV >= {MIN_EV:.0%}")
    log("=" * 78)
    S = R.filter(pl.col("played") & pl.col("o").is_not_null())
    o = S["o"].to_numpy()
    ll = lambda p, m: float(-(o[m] * np.log(p[m]) + (1 - o[m]) * np.log(1 - p[m])).mean())
    pm = np.clip(S["p_over_power"].to_numpy(), 1e-4, 1 - 1e-4)
    pmod = np.clip(S["p_model"].to_numpy(), 1e-4, 1 - 1e-4)
    pb = np.clip(S["p_blend"].to_numpy(), 1e-4, 1 - 1e-4)
    log("\n(a) PROBABILITY OF THE OVER: log loss (lower is better)")
    for lab, m in [("2024", S["season"].to_numpy() == 2024), (f"held-out {HELD_FROM}+", S["season"].to_numpy() >= HELD_FROM)]:
        log(f"  {lab:16s} ({m.sum():,} props): market {ll(pm, m):.4f}   model alone {ll(pmod, m):.4f}   blend {ll(pb, m):.4f}")
    last = params[max(params)]
    log(f"  latest blend: a = {last['a']:+.3f} (over bias), b = {last['b']:.3f} (weight on market), "
        f"c = {last['c']:.3f} (share of our disagreement kept), from {last['n_train']:,} props")
    H = S["season"].to_numpy() >= HELD_FROM
    log("  held-out calibration of the blend:")
    for lo, hi in [(0, .38), (.38, .44), (.44, .5), (.5, .56), (.56, 1)]:
        m = H & (pb >= lo) & (pb < hi)
        if m.sum():
            log(f"     predicted {pb[m].mean():.3f}   actual {o[m].mean():.3f}   ({m.sum():,} props)")
    log("  held-out: where the model disagreed with the market, what happened (over rate)")
    dd = pmod - pm
    for lo, hi in [(-1, -.1), (-.1, -.05), (-.05, 0), (0, .05), (.05, .1), (.1, 1)]:
        m = H & (dd >= lo) & (dd < hi)
        if m.sum() >= 50:
            log(f"     model minus market {lo:+.2f} to {hi:+.2f}: market {pm[m].mean():.3f}  model {pmod[m].mean():.3f}  "
                f"blend {pb[m].mean():.3f}  actual {o[m].mean():.3f}  ({m.sum():,})")

    log("\n(b) BETS: return per $1 (ROI), 90% interval from resampling whole weeks")
    B = R.filter(pl.col("played") & pl.col("ev").is_not_null() & (pl.col("result") != "pending"))
    ev = B["ev"].to_numpy()
    u = B["units"].to_numpy()
    wk = B["key"].to_numpy()
    seas = B["season"].to_numpy()
    qc = B["qb_changed"].to_numpy().astype(bool)
    under = B["side"].to_numpy() == "under"
    for lab, msk in [("2024", seas == 2024), (f"held-out {HELD_FROM}+", seas >= HELD_FROM),
                     (f"held-out, no QB change", (seas >= HELD_FROM) & ~qc)] + \
                    [(f"  {s}", seas == s) for s in sorted(set(seas[seas >= HELD_FROM]))]:
        log(f"  {lab}")
        for th in [0.0, 0.03, 0.05, 0.08]:
            m = msk & (ev >= th)
            if m.sum() < 20:
                continue
            ci = _boot(u[m], wk[m])
            log(f"     EV >= {th:.0%}: {m.sum():5,} bets  {(under[m]).mean():.0%} unders  promised {ev[m].mean():+.1%}  "
                f"actual {u[m].mean():+.1%}  [{ci[0]:+.1%}, {ci[1]:+.1%}]  {u[m].sum():+.1f} units")
    # baselines
    Sh = S.filter(pl.col("season") >= HELD_FROM)
    oh = Sh["o"].to_numpy()
    uu = np.where(oh == 0, Sh["best_under_decimal"].to_numpy() - 1, -1.0)
    log(f"  baseline - bet EVERY under at the best price, held-out: {len(uu):,} bets, ROI {uu.mean():+.1%}")
    log("  (the market leans to overs; the model's value is in WHICH unders, and how much: see the EV rows)")
    log("\n(c) PROMISED vs DELIVERED, held-out bets")
    m0 = seas >= HELD_FROM
    for lo, hi in [(0, .02), (.02, .04), (.04, .06), (.06, .1), (.1, 1)]:
        m = m0 & (ev >= lo) & (ev < hi)
        if m.sum() >= 20:
            log(f"     EV {lo:.0%}-{hi:.0%}: promised {ev[m].mean():+.1%}  actual {u[m].mean():+.1%}  ({m.sum():,} bets)")
    log("\n(d) BANKROLL, held-out, betting the rules above (stakes from the bankroll at the start of each week)")
    Rh = R.filter(pl.col("season") >= HELD_FROM)
    for lab, kw in [(f"{KELLY_FRACTION:g} Kelly, max {MAX_STAKE:.0%} a bet", {}), ("flat 1% a bet", {"flat": 0.01})]:
        bk, dd_ = _bank(Rh, **kw)
        bk2, dd2 = _bank(Rh.filter(~pl.col("qb_changed")), **kw)
        log(f"  {lab:28s}: bankroll x{bk:.2f} (worst drawdown {dd_:.0%});  without QB-change games x{bk2:.2f} ({dd2:.0%})")
    log("  These assume every bet was accepted at the morning price. Real prop limits are small and books")
    log("  limit winning accounts, so treat bankroll growth as an upper bound.")
    log("")


# ============================================================================ 6. tests
def _week(d, S, off, k):
    R, _ = _run(d, S, off, [k], quiet=True)
    return R.sort("game_id", "gsis_id")


def _cmp(a, b):
    cols = ["p_blend", "ev", "stake"]
    if a.height != b.height:
        return float("inf")
    return max(float(np.nanmax(np.abs(a[c].fill_null(0).to_numpy() - b[c].fill_null(0).to_numpy()))) if a.height else 0.0 for c in cols)


def leakage_test(season, week):
    k = season * 100 + week
    d, S = load_props()
    full = _week(d, S, load_offers(d), k)
    d2, S2 = load_props(cutoff=(season, week))
    cut = _week(d2, S2, load_offers(d2), k)
    diff = _cmp(full, cut)
    ok = diff < 1e-12
    msg = f"LEAKAGE TEST {season} week {week}: {full.height} props. max |difference| = {diff:.3g} -> {'PASSED' if ok else 'FAILED'}"
    log(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leakage_test.txt").write_text(msg + "\n", encoding="utf-8")
    return ok


def equivalence_test(season, week):
    k = season * 100 + week
    d, S = load_props()
    off = load_offers(d)
    keys = sorted(d.filter((pl.col("season") == season) & (pl.col("key") <= k))["key"].unique().to_list())
    chain, _ = _run(d, S, off, keys, quiet=True)
    chain = chain.filter(pl.col("key") == k).sort("game_id", "gsis_id")
    single = _week(d, S, off, k)
    diff = _cmp(chain, single)
    ok = diff < 1e-12
    msg = f"EQUIVALENCE TEST {season} week {week}: {single.height} props. max |difference| backtest vs weekly run = {diff:.3g} -> {'PASSED' if ok else 'FAILED'}"
    log(msg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equivalence_test.txt").write_text(msg + "\n", encoding="utf-8")
    return ok


# ============================================================================ 7. upcoming picks
def _now_et():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")


def upcoming():
    """Every game that has not kicked off yet: the latest odds snapshot for each prop (from the
    live collector, via clean_odds.py), priced with the blend fitted on every settled prop.
    Writes upcoming_picks.csv (one row per prop) and upcoming_board.json (every prop and every
    book's price, for the simulator's This week page)."""
    now = _now_et()
    con = pl.read_parquet(ODDS / "receptions_odds_consensus.parquet")
    played = pl.read_parquet(FEAT / "player_games.parquet").filter(pl.col("played"))["game_id"].unique().to_list()
    live = con.filter((pl.col("source") == "live") & ~pl.col("game_id").is_in(played) & (pl.col("kickoff_et") > now))
    rec_up = (pl.read_parquet(REC / "player_receptions.parquet")
              .filter((pl.col("mode") == "B") & ~pl.col("game_id").is_in(played)))
    games = pl.read_parquet(FEAT / "games.parquet").select("game_id", "gameday", "gametime", "home_team", "away_team")
    games = games.with_columns((pl.col("gameday") + " " + pl.col("gametime").fill_null("00:00")).alias("kickoff_et"))
    rec_up = rec_up.join(games.select("game_id", "kickoff_et"), on="game_id", how="left").filter(
        pl.col("kickoff_et") > now)
    hist, _ = load_props()
    X = design(hist)
    o = hist["o"].to_numpy()
    tr = hist["played"].fill_null(False).to_numpy() & np.isfinite(o)
    b = fit_blend(X[tr], o[tr])
    log(f"UPCOMING (as of {now} ET): {rec_up['game_id'].n_unique()} games not started, "
        f"{rec_up.height} player forecasts; blend a={b[0]:+.3f} b={b[1]:.3f} c={b[2]:.3f} from {int(tr.sum()):,} props")
    U = pl.DataFrame()
    offers_out = []
    if live.height:
        # each prop's most recent snapshot
        latest = live.sort("snapshot_utc").group_by("game_id", "gsis_id").agg(pl.all().last())
        d, S = load_props(con=latest)
        d = d.filter(pl.col("played").is_null() | ~pl.col("played").fill_null(False))
        if d.height:
            d, S = load_props(con=latest.join(d.select("game_id", "gsis_id"), on=["game_id", "gsis_id"]))
            off = load_offers(d, snapshot=latest.select("game_id", "gsis_id", "snapshot"))
            rows = np.arange(d.height)
            recs = stake_week(price_week(d, S, off, rows, b))
            U = pl.DataFrame(recs, infer_schema_length=None).join(
                d.with_row_index("i").select("i", "season", "week", "game_id", "gsis_id", "player", "position",
                                             "player_team", "opponent", "line", "n_books", "p_over_power", "p_model",
                                             "rec_mean", "targets_mean", "catch_prob", "p_avail", "rs", "kickoff_et",
                                             "snapshot", "snapshot_utc"), on="i")
            # every book's price, priced with the same tilted distribution
            pb = U.sort("i")["p_blend"].to_numpy()
            kc = np.clip(np.floor(d["line"].to_numpy()).astype(int), 0, K - 1)
            St = expit(_lg(S) + (_lg(pb) - _lg(S[np.arange(d.height), kc]))[:, None])
            allo = load_offers_all(d, latest)
            if allo.height:
                j = allo["i"].to_numpy()
                _, pO, pU, pP = _p_over(St, j, allo["line"].to_numpy())
                dO, dU = allo["over_decimal"].to_numpy(), allo["under_decimal"].to_numpy()
                allo = allo.with_columns(pl.Series("p_over", pO), pl.Series("p_under", pU), pl.Series("p_push", pP),
                                         pl.Series("ev_over", pO * (dO - 1) - (1 - pO - pP)),
                                         pl.Series("ev_under", pU * (dU - 1) - (1 - pU - pP)))
                offers_out = allo
    OUT.mkdir(parents=True, exist_ok=True)
    if U.height:
        U = U.sort("ev", descending=True, nulls_last=True)
        U.drop("i").write_csv(OUT / "upcoming_picks.csv")
        bets = U.filter(pl.col("bet"))
        log(f"  {U.height} props with odds; {bets.height} bets (EV >= {MIN_EV:.0%}); total stake "
            f"{bets['stake'].sum():.1%} of bankroll")
        for r in bets.head(60).iter_rows(named=True):
            am = (r["decimal"] - 1) * 100 if r["decimal"] >= 2 else -100 / (r["decimal"] - 1)
            log(f"  {r['kickoff_et'][5:]} {r['player'][:22]:22s} {r['position']:2s} {r['player_team']:3s} {r['side']:5s} "
                f"{r['bet_line']:4.1f} {am:+5.0f} @{r['book'][:11]:11s} model {r['rec_mean']:4.1f}  P(win) {r['p_win']:.0%}  "
                f"EV {r['ev']:+.1%}  stake {r['stake']:.2%}")
    else:
        log("  no live odds yet for games that have not started. Run pull_odds_now.py (or wait for the")
        log("  scheduled collector), then clean_odds.py, then model_picks.py --upcoming")
        log("  (or simply: run_weekly.py --picks --pull).")
    write_board(rec_up, U, offers_out, games, now, b)
    return U


def load_offers_all(d, latest):
    lng = (pl.read_parquet(ODDS / "receptions_odds_long.parquet")
           .filter(pl.col("market") == "player_receptions")
           .join(latest.select("game_id", "gsis_id", "snapshot"), on=["game_id", "gsis_id", "snapshot"], how="inner")
           .select("game_id", "gsis_id", "bookmaker", "line", "over_decimal", "under_decimal")
           .drop_nulls(["over_decimal", "under_decimal"]))
    if BOOKS:
        lng = lng.filter(pl.col("bookmaker").is_in(BOOKS))
    idx = d.select("game_id", "gsis_id").with_row_index("i")
    return lng.join(idx, on=["game_id", "gsis_id"], how="inner").sort("i", "bookmaker", "line")


def write_board(rec_up, U, offers, games, now, b):
    """upcoming_board.json for the simulator: every forecast player in games not yet started,
    his receptions distribution, the market and blend where a line exists, and every book."""
    props = []
    Ud = {(r["game_id"], r["gsis_id"]): r for r in U.iter_rows(named=True)} if U.height else {}
    od = {}
    if isinstance(offers, pl.DataFrame) and offers.height:
        for r in offers.iter_rows(named=True):
            od.setdefault((r["game_id"], r["gsis_id"]), []).append(
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("game_id", "gsis_id", "i")})
    for r in rec_up.iter_rows(named=True):
        u = Ud.get((r["game_id"], r["gsis_id"]))
        if r["rec_mean"] < 0.3 and u is None:
            continue
        p = np.asarray(r["pmf"], float)
        p = p / p.sum()
        nz = np.flatnonzero(p > 5e-4)
        lo, hi = (int(nz[0]), int(nz[-1]) + 1) if len(nz) else (0, 1)
        row = {"game_id": r["game_id"], "kickoff_et": r["kickoff_et"], "season": r["season"], "week": r["week"],
               "gsis_id": r["gsis_id"], "player": r["player_name"], "position": r["position"], "team": r["team"],
               "status": r["rs"] or "", "p_plays": round(float(r["p_avail"]), 3),
               "rec_mean": round(float(r["rec_mean"]), 2), "rec_sd": round(float(r["rec_sd"]), 2),
               "targets_mean": round(float(r["targets_mean"]), 2), "catch_prob": round(float(r["catch_prob"]), 3),
               "pmf_start": lo, "pmf": [round(float(x), 4) for x in p[lo:hi]]}
        if u is not None:
            row.update({"line": u["line"], "n_books": u["n_books"], "mkt_over": round(float(u["p_over_power"]), 4),
                        "model_over": round(float(u["p_model"]), 4), "blend_over": round(float(u["p_blend"]), 4),
                        "side": u.get("side"), "book": u.get("book"), "bet_line": u.get("bet_line"),
                        "decimal": u.get("decimal"), "p_win": None if u.get("p_win") is None else round(u["p_win"], 4),
                        "ev": None if u.get("ev") is None else round(u["ev"], 4), "bet": bool(u.get("bet")),
                        "stake": round(float(u.get("stake") or 0), 4), "snapshot": u["snapshot"],
                        "snapshot_utc": u["snapshot_utc"], "offers": od.get((r["game_id"], r["gsis_id"]), [])})
        props.append(row)
    g = games.join(rec_up.select("game_id").unique(), on="game_id").sort("kickoff_et")
    board = {"made_at_et": now, "settings": {"BOOKS": BOOKS, "MIN_EV": MIN_EV, "KELLY_FRACTION": KELLY_FRACTION,
                                             "MAX_STAKE": MAX_STAKE, "MAX_WEEK": MAX_WEEK},
             "blend": {"a": float(b[0]), "b": float(b[1]), "c": float(b[2])},
             "games": g.to_dicts(), "props": props}
    (OUT / "upcoming_board.json").write_text(json.dumps(board), encoding="utf-8")
    log(f"  wrote {OUT / 'upcoming_board.json'}: {len(props)} players, "
        f"{sum(1 for p in props if 'line' in p)} with lines - load it on the simulator's This week page")


def save(R, params):
    OUT.mkdir(parents=True, exist_ok=True)
    R.write_parquet(OUT / "picks_backtest.parquet")
    (OUT / "picks_params.json").write_text(json.dumps({"settings": {"BOOKS": BOOKS, "ALT_LINES": ALT_LINES, "MIN_EV": MIN_EV,
        "KELLY_FRACTION": KELLY_FRACTION, "MAX_STAKE": MAX_STAKE, "MAX_WEEK": MAX_WEEK, "PRIOR_LAMBDA": PRIOR_LAMBDA},
        "weekly_blend": params}, indent=1), encoding="utf-8")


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
    if a.upcoming:
        upcoming()
        return
    t0 = time.time()
    d, S = load_props()
    off = load_offers(d)
    keys = sorted(d["key"].unique().to_list())
    log(f"backtesting {len(keys)} weeks, {d.height:,} props ...")
    R, params = _run(d, S, off, keys)
    save(R, params)
    validate(R, params)
    (OUT / "validation_report.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    upcoming()
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
