# =============================================================================
#  NFL RECEPTIONS MODEL - THIS WEEK'S BOARD (for the simulator)
#
#  WHAT IT DOES
#    Collects everything the model says about one NFL week into a single file the simulator's
#    "This week" and "Picks" pages read: every game (simulated scores, margin, chance to cover,
#    each team's plays / dropbacks / targets), every receiver (targets and receptions
#    distributions if he plays), every prop with odds, and the RULE 8 picks (rule 7 before 2026 week 14):
#
#      rule 1  model mean at least 1 reception from the line          -> pick that side
#      rule 2  model P(over) at least 10 points from the market's     -> pick that side
#      rule 3  rule 1 or rule 2 (if they disagree: no pick)
#      rule 4  rule 3, unless the blended EV of that side is above 20%
#      rule 5  rule 4 with blended EV 5-10% -> 1 unit, 10-20% -> 2 units
#      rule 6  rule 5's bets at their units, plus every other rule-2 pick at 1 unit
#      rule 7  rule 6, plus: a prop with no rule-6 bet whose better side has a blended EV of
#              10-20% -> that side, 2 units ("EV only")
#              (backtest 2024-2026: 2,981 bets, 3,548 units, +220.0 units, +6.2% ROI)
#      RULE 8  rule 7, keeping only bets whose blended EV at the best price is 0% or more
#              (backtest 2024-2026: 2,375 bets, 2,942 units, +209.8 units, +7.1% ROI -
#               test_pick_rules.py). Used from 2026 week 14 (RULE8_FROM); earlier weeks keep rule 7.
#
#    EV uses the blended probability (model + market, Phase 8) at the best price among
#    BOOKS (model_picks.py) at the consensus line. Games already started or finished stay on
#    the board (with results when known); prices are each game's game-day morning odds.
#    A player ruled Out (official report or data/reference/player_overrides.csv) gets no pick.
#    Each game also carries its spread / total / moneyline prices, the model's chance of each side
#    (pushes left out) and its context (division, prime time, weather, rest) for the simulator's
#    Spreads & totals page, which shows this week's games that match your history filters. With Phase 9
#    (model_team_strength.py + model_game_sim.py --targets model) each game also carries the model's OWN
#    spread and total ("o_" fields) and its chances from simulations scaled to them.
#
#  RUN (run_weekly.py does this for you)
#    .venv\Scripts\python.exe make_board.py              the current week
#    .venv\Scripts\python.exe make_board.py --week 2026-12   any past week (morning odds)
#
#  OUTPUT  data/picks/week_board.json   (load it on the simulator's This week page)
# =============================================================================

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy.special import expit

import model_picks as mp

HERE = Path(__file__).resolve().parent
FEAT = HERE / "data" / "features"
OUT = HERE / "data" / "picks"
ET = ZoneInfo("America/New_York")
N_SCORES = 200
EV_ONLY_MIN, EV_ONLY_MAX, EV_ONLY_UNITS = 0.10, 0.20, 2     # rule 7's extra bets
RULE8_FROM = 202614       # rule 8 (rule 7 + blended EV of 0% or more) from 2026 week 14; earlier weeks keep rule 7
LEDGER = HERE / "data" / "picks" / "pick_ledger.json"
ARCHIVE = HERE / "data" / "picks" / "game_archive"
# THE GAME ARCHIVE: every run before a game kicks off saves that game's whole board record (simulated scores,
# team and player distributions, the model's own lines, props, picks) to game_archive/<game_id>.json.
# After kickoff the board shows the saved record exactly as it was and only adds what happened (scores,
# actual counts, won/lost). A later rebuild of history (--history) cannot change it.
ACTUAL_KEYS = ("tgt_actual", "rec_actual", "did_not_play")


def grade(pk, rec_actual, played, did_not_play):
    """Result and profit of a pick from what happened."""
    pk = {k: v for k, v in pk.items() if k not in ("result", "profit")}
    if not pk.get("pick"):
        return pk
    if rec_actual is not None:
        L = pk["line"]
        won = rec_actual > L if pk["pick"] == "over" else rec_actual < L
        pk["result"] = "push" if rec_actual == L else ("won" if won else "lost")
        pk["profit"] = 0.0 if rec_actual == L else round(pk["units"] * ((pk["price"] - 1) if won else -1), 3)
    elif played and did_not_play:
        pk["result"], pk["profit"] = "void", 0.0
    return pk


def strip_outcomes(game):
    """A game record as it stood before kickoff: no scores, actual counts or results."""
    g = json.loads(json.dumps(game))
    g.update({"status": "upcoming", "home_score": None, "away_score": None})
    for t in g.get("teams", {}).values():
        for k in [k for k in t if k.endswith("_actual")]:
            t.pop(k)
        for p in t.get("players", []):
            for k in ACTUAL_KEYS:
                p.pop(k, None)
            if p.get("prop"):
                p["prop"] = {k: v for k, v in p["prop"].items() if k not in ("result", "profit")}
    return g


def from_archive(arch, fresh):
    """The archived pre-kickoff record + what happened (from this run's fresh record)."""
    out = json.loads(json.dumps(arch))
    for k in ("status", "home_score", "away_score"):
        out[k] = fresh.get(k)
    played = fresh.get("status") == "final"
    for side, ta in out.get("teams", {}).items():
        tf = fresh.get("teams", {}).get(side, {})
        for k in [k for k in tf if k.endswith("_actual")]:
            ta[k] = tf[k]
        fp = {p["gsis_id"]: p for p in tf.get("players", [])}
        seen = set()
        for p in ta.get("players", []):
            seen.add(p["gsis_id"])
            f = fp.get(p["gsis_id"], {})
            for k in ACTUAL_KEYS:
                if k in f:
                    p[k] = f[k]
            if p.get("prop"):
                p["prop"] = grade(p["prop"], f.get("rec_actual"), played, f.get("did_not_play"))
        for gsis, f in fp.items():           # someone who got a target but was not on the pre-game list
            if gsis not in seen and f.get("rec_actual") is not None and (f.get("tgt_actual") or 0) > 0:
                ta.setdefault("players", []).append({k: v for k, v in f.items() if k != "prop"})
    out["archived"] = True
    return out
def live_record(ledger, now):
    """Every bet locked BEFORE kickoff (the pick ledger), for games that have kicked off, graded from
    the real box score. Picks first locked after kickoff are left out: they were not made live."""
    if not ledger:
        return []
    gids = list(ledger)
    gm = pl.read_parquet(FEAT / "games.parquet").filter(pl.col("game_id").is_in(gids)).with_columns(
        (pl.col("gameday") + " " + pl.col("gametime").fill_null("00:00")).alias("kickoff_et"))
    games = {r["game_id"]: r for r in gm.iter_rows(named=True)}
    act = {(r["game_id"], r["gsis_id"]): r["receptions"] for r in pl.read_parquet(FEAT / "player_games.parquet")
           .filter(pl.col("game_id").is_in(gids) & pl.col("played")).select("game_id", "gsis_id", "receptions").iter_rows(named=True)}
    names = {r[0]: (r[1], r[2]) for r in pl.read_parquet(HERE / "data/raw/nflverse/players/players.parquet")
             .select("gsis_id", "display_name", "position").iter_rows()}
    out = []
    for gid, led in ledger.items():
        g = games.get(gid)
        if g is None or (g["kickoff_et"] or "9999") > now or "after kickoff" in str(led.get("source", "")):
            continue                                  # not started yet, or locked only after kickoff
        who = {}
        ap = ARCHIVE / f"{gid}.json"
        if ap.exists():
            for t in json.loads(ap.read_text(encoding="utf-8")).get("teams", {}).values():
                for p in t.get("players", []):
                    who[p["gsis_id"]] = (p.get("player"), p.get("position"), t.get("team"))
        for gsis, pk in led["props"].items():
            if not pk.get("units") or not pk.get("pick"):
                continue
            nm, pos, team = who.get(gsis) or (*names.get(gsis, (gsis, "")), None)
            played = bool(g["played"])
            graded = grade(pk, act.get((gid, gsis)), played, played and (gid, gsis) not in act)
            out.append({"season": g["season"], "week": g["week"], "game_id": gid, "kickoff_et": g["kickoff_et"],
                        "home": g["home_team"], "away": g["away_team"], "team": team, "player": nm, "position": pos,
                        "pick": pk["pick"], "line": pk["line"], "price": pk.get("price"), "book": pk.get("book"),
                        "units": pk["units"], "ev": pk.get("ev_over") if pk["pick"] == "over" else pk.get("ev_under"),
                        "blend_over": pk.get("blend_over"), "mkt_over": pk.get("mkt_over"), "model_over": pk.get("model_over"),
                        "rule1": bool(pk.get("rule1")), "rule2": bool(pk.get("rule2")), "ev_only": bool(pk.get("ev_only")),
                        "provisional": bool(pk.get("provisional")), "locked_at": led.get("locked_at"),
                        "actual": act.get((gid, gsis)), "result": graded.get("result"), "profit": graded.get("profit")})
    out.sort(key=lambda r: (r["kickoff_et"], r["game_id"], r["player"] or ""))
    return out


# THE PICK LEDGER: every run made BEFORE a game kicks off records that game's picks here (the latest
# pre-kickoff run wins). Once the game has kicked off its picks are never recomputed: later runs show
# the ledger's picks and only add results. So what you saw before kickoff is what gets graded.


def trim(p, eps=5e-4):
    p = np.asarray(p, float)
    p = p / p.sum() if p.sum() > 0 else p
    nz = np.flatnonzero(p > eps)
    if not len(nz):
        return 0, [1.0]
    return int(nz[0]), [round(float(x), 4) for x in p[nz[0]:nz[-1] + 1]]


def rule6(mean, line, pm, pk, pb, best_o, best_u):
    """Returns (side, units, flags) for one prop. side: 'over'/'under'/None."""
    r1 = 1 if mean - line >= 1 else (-1 if line - mean >= 1 else 0)
    r2 = 1 if pm - pk >= 0.10 else (-1 if pk - pm >= 0.10 else 0)
    r3 = r1 if r1 else r2
    if r1 and r2 and r1 != r2:
        r3 = 0
    ev3 = None
    stake5 = 0
    if r3:
        dec = best_o if r3 == 1 else best_u
        pw = pb if r3 == 1 else 1 - pb
        if dec and dec > 1:
            ev3 = pw * (dec - 1) - (1 - pw)
            if ev3 <= 0.20:
                stake5 = 1 if 0.05 <= ev3 < 0.10 else (2 if 0.10 <= ev3 <= 0.20 else 0)
    side, units = (r3, stake5) if stake5 else ((r2, 1) if r2 else (0, 0))
    return ({1: "over", -1: "under"}.get(side), units,
            {"rule1": bool(r1), "rule2": bool(r2), "rule5_units": stake5, "rule3_ev": None if ev3 is None else round(ev3, 4)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", help="SEASON-WEEK, e.g. 2026-12 (default: the current week)")
    ap.add_argument("--seed-ledger", metavar="BOARD_JSON",
                    help="one-time: take the picks of every game that has kicked off from an earlier week_board.json "
                         "(e.g. a copy restored from OneDrive version history) and lock them in the pick ledger")
    ap.add_argument("--latest-odds", metavar="TEAMS_OR_GAMES", default="",
                    help="price these games (team abbreviations or game ids, comma-separated, e.g. MIN) at their NEWEST odds "
                         "before kickoff instead of the game-day morning lock. Off-process: their picks are marked provisional")
    a = ap.parse_args()
    now = os.environ.get("BOARD_NOW") or datetime.now(ET).strftime("%Y-%m-%d %H:%M")   # BOARD_NOW: tests only
    ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else {}
    if a.seed_ledger:
        old_b = json.loads(Path(a.seed_ledger).read_text(encoding="utf-8"))
        n = 0
        for g in old_b.get("games", []):
            if (g.get("kickoff_et") or "9999") > now:
                continue                                    # not started yet: its picks are made fresh
            props = {p["gsis_id"]: {k: v for k, v in p["prop"].items() if k not in ("result", "profit")}
                     for t in g["teams"].values() for p in t["players"] if p.get("prop")}
            ledger[g["game_id"]] = {"locked_at": old_b.get("made_at_et"), "source": str(a.seed_ledger), "props": props}
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            (ARCHIVE / f"{g['game_id']}.json").write_text(json.dumps(strip_outcomes(g)), encoding="utf-8")
            n += 1
        print(f"pick ledger + game archive: locked {n} games from {a.seed_ledger} (board made {old_b.get('made_at_et')} ET)")
    games = pl.read_parquet(FEAT / "games.parquet").with_columns(
        (pl.col("gameday") + " " + pl.col("gametime").fill_null("00:00")).alias("kickoff_et"),
        (pl.col("season") * 100 + pl.col("week")).alias("key"))
    if a.week:
        s, w = map(int, a.week.split("-"))
        key = s * 100 + w
    else:
        up = games.filter(~pl.col("played"))
        key = int(up["key"].min()) if up.height else int(games["key"].max())
    s, w = divmod(key, 100)
    G = games.filter(pl.col("key") == key).sort("kickoff_et", "game_id")
    gids = G["game_id"].to_list()
    want = {x.strip().upper() for x in a.latest_odds.split(",") if x.strip()}
    late = {r["game_id"] for r in G.iter_rows(named=True)
            if r["game_id"].upper() in want or r["home_team"] in want or r["away_team"] in want}
    if want:
        print(f"newest odds (not the morning lock) for: {', '.join(sorted(late)) or 'NO MATCHING GAME - check the team or game id'}")
    # spread / total / moneyline prices (nflverse schedule: the current line when downloaded, the
    # closing line once played) for the simulator's Spreads & totals page
    sched = pl.read_parquet(HERE / "data/raw/nflverse/schedules/schedules.parquet").filter(pl.col("game_id").is_in(gids)).select(
        "game_id", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "home_moneyline", "away_moneyline")
    G = G.join(sched, on="game_id", how="left")

    # ---- game level: Phase 3 simulations, Phase 4 volume, projected QBs, actuals
    tgs = pl.read_parquet(HERE / "data/sim/team_game_sims.parquet").filter(pl.col("game_id").is_in(gids))
    vol = pl.read_parquet(HERE / "data/volume/team_volume.parquet").filter(pl.col("game_id").is_in(gids))
    tg = pl.read_parquet(FEAT / "team_games.parquet").filter(pl.col("game_id").is_in(gids))
    names = {r[0]: r[1] for r in pl.read_parquet(HERE / "data/raw/nflverse/players/players.parquet")
             .select("gsis_id", "display_name").iter_rows()}
    scores = {}
    for f in (f"sims_{s}.npz", f"sims_upcoming_{s}.npz"):          # upcoming file wins
        p = HERE / "data" / "sim" / f
        if p.exists():
            with np.load(p) as z:
                for i, g in enumerate(z["game_id"]):
                    if str(g) in gids:
                        scores[str(g)] = z["score"][i].astype(float)

    # ---- Phase 9: the model's own spread / total, and simulations scaled to it (data/sim_model/)
    own_scores = {}
    for f in (f"sims_{s}.npz", f"sims_upcoming_{s}.npz"):
        p = HERE / "data" / "sim_model" / f
        if p.exists():
            with np.load(p) as z:
                for i, g in enumerate(z["game_id"]):
                    if str(g) in gids:
                        own_scores[str(g)] = z["score"][i].astype(float)
    sp_ = HERE / "data" / "strength" / "game_strength.parquet"
    own_lines = ({r["game_id"]: r for r in pl.read_parquet(sp_).filter(pl.col("game_id").is_in(gids))
                  .select("game_id", "model_margin", "model_total").iter_rows(named=True)} if sp_.exists() else {})

    # ---- players: Phase 5 targets and Phase 7 receptions (before inactives, if he plays)
    pt = pl.read_parquet(HERE / "data/share/player_targets.parquet").filter(
        (pl.col("mode") == "B") & pl.col("game_id").is_in(gids))
    pr = pl.read_parquet(HERE / "data/receptions/player_receptions.parquet").filter(
        (pl.col("mode") == "B") & pl.col("game_id").is_in(gids)).select(
        "game_id", "gsis_id", pl.col("pmf").alias("rpmf"), "rec_mean", "rec_sd", "catch_prob")
    act = pl.read_parquet(FEAT / "player_games.parquet").filter(pl.col("game_id").is_in(gids) & pl.col("played")).select(
        "game_id", "gsis_id", pl.col("targets").alias("a_tgt"), pl.col("receptions").alias("a_rec"))
    P = pt.join(pr, on=["game_id", "gsis_id"], how="left").join(act, on=["game_id", "gsis_id"], how="left")

    # ---- odds: each game's GAME-DAY MORNING odds, the same moment the backtest priced every prop
    # (10 AM ET on game day, or 3 hours before kickoff if that is earlier - the collector's "morning" rule).
    # A run at any later time picks the same snapshot again, so finished games never change.
    #   1. the historical morning snapshot, when it exists (what test_pick_rules.py uses)
    #   2. else the latest live snapshot taken from 60 minutes before to 15 minutes after that moment
    #      (prefer one with 3+ books)
    #   3. else the earliest live one from 15 to 90 minutes after it (prefer 3+ books)
    #   4. else (run before that morning, or no snapshot near it) the latest before kickoff, marked
    #      PROVISIONAL: not what the backtest measured, so not an official pick yet
    con = pl.read_parquet(mp.ODDS / "receptions_odds_consensus.parquet").filter(pl.col("game_id").is_in(gids))
    con = con.join(G.select("game_id", pl.col("kickoff_et").alias("_ko")), on="game_id")
    con = con.with_columns(
        pl.col("snapshot_utc").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", strict=False).dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York").dt.replace_time_zone(None).alias("_snap"),
        pl.col("_ko").str.to_datetime("%Y-%m-%d %H:%M", strict=False).alias("_kot"))
    con = con.with_columns(pl.min_horizontal(pl.col("_kot").dt.truncate("1d") + pl.duration(hours=10),
                                             pl.col("_kot") - pl.duration(hours=3)).alias("_morning"))
    has_live = set(con.filter((pl.col("source") == "live") & (pl.col("_snap") < pl.col("_kot")))["game_id"].to_list())
    if late - has_live:
        print(f"!! no live odds saved yet for {', '.join(sorted(late - has_live))}: kept the morning odds. Pull odds first (run_weekly.py --pull).")
    late &= has_live
    con = con.with_columns(pl.col("game_id").is_in(list(late)).alias("_late"))
    morning = con.filter((pl.col("snapshot") == "hist_morning") & ~pl.col("_late"))
    live = con.filter((pl.col("source") == "live") & (pl.col("_snap") < pl.col("_kot"))).join(
        morning.select("game_id", "gsis_id"), on=["game_id", "gsis_id"], how="anti").with_columns(
        (pl.col("n_books") >= 3).alias("_deep"),
        pl.col("_snap").is_between(pl.col("_morning") - pl.duration(minutes=60), pl.col("_morning") + pl.duration(minutes=15)).alias("_w1"),
        (pl.col("_snap") > pl.col("_morning") + pl.duration(minutes=15)).and_(
            pl.col("_snap") <= pl.col("_morning") + pl.duration(minutes=90)).alias("_w2"))
    keys_ = ["game_id", "gsis_id"]
    live = live.with_columns(pl.col("_w1") & ~pl.col("_late"), pl.col("_w2") & ~pl.col("_late"))   # --latest-odds games skip the morning lock
    w1 = live.filter(pl.col("_w1")).sort("_deep", "_snap").group_by(keys_).agg(pl.all().last())
    w2 = (live.filter(pl.col("_w2")).join(w1.select(keys_), on=keys_, how="anti")
          .sort(pl.col("_deep").not_(), "_snap").group_by(keys_).agg(pl.all().first()))
    rest = (live.join(pl.concat([w1.select(keys_), w2.select(keys_)]), on=keys_, how="anti")
            .sort("_deep", "_snap").group_by(keys_).agg(pl.all().last()).with_columns(pl.lit(True).alias("_prov")))
    drop = ["_ko", "_kot", "_snap", "_morning", "_deep", "_w1", "_w2", "_late"]
    sel = pl.concat([morning.with_columns(pl.lit(False).alias("_prov")), w1.with_columns(pl.lit(False).alias("_prov")),
                     w2.with_columns(pl.lit(False).alias("_prov")), rest], how="diagonal_relaxed")
    provisional = {(r[0], r[1]) for r in sel.filter(pl.col("_prov")).select(keys_).iter_rows()}
    sel = sel.drop([c for c in drop + ["_prov"] if c in sel.columns])
    props = {}
    blend = None
    if sel.height:
        hist, _ = mp.load_props()
        tr = mp.training_mask(hist, key)
        b = mp.fit_blend(mp.design(hist)[tr], hist["o"].to_numpy()[tr])
        blend = {"a": float(b[0]), "b": float(b[1]), "c": float(b[2]), "n_props": int(tr.sum())}
        d, S = mp.load_props(con=sel)
        if d.height:
            pb = expit(mp.design(d) @ b)
            kc = np.clip(np.floor(d["line"].to_numpy()).astype(int), 0, mp.K - 1)
            St = expit(mp._lg(S) + (mp._lg(pb) - mp._lg(S[np.arange(d.height), kc]))[:, None])
            lng = (pl.read_parquet(mp.ODDS / "receptions_odds_long.parquet")
                   .filter(pl.col("market") == "player_receptions")
                   .join(sel.select("game_id", "gsis_id", "snapshot"), on=["game_id", "gsis_id", "snapshot"], how="inner")
                   .select("game_id", "gsis_id", "bookmaker", "line", "over_decimal", "under_decimal")
                   .drop_nulls(["over_decimal", "under_decimal"]))
            if mp.BOOKS:
                lng = lng.filter(pl.col("bookmaker").is_in(mp.BOOKS))
            off = lng.join(d.select("game_id", "gsis_id").with_row_index("i"), on=["game_id", "gsis_id"]).sort("i", "bookmaker", "line")
            offers = {}
            if off.height:
                j = off["i"].to_numpy()
                _, pO, pU, pP = mp._p_over(St, j, off["line"].to_numpy())
                dO, dU = off["over_decimal"].to_numpy(), off["under_decimal"].to_numpy()
                for n, r in enumerate(off.iter_rows(named=True)):
                    offers.setdefault(r["i"], []).append({
                        "book": r["bookmaker"], "line": r["line"], "over": round(r["over_decimal"], 3), "under": round(r["under_decimal"], 3),
                        "ev_over": round(float(pO[n] * (dO[n] - 1) - (1 - pO[n] - pP[n])), 4),
                        "ev_under": round(float(pU[n] * (dU[n] - 1) - (1 - pU[n] - pP[n])), 4)})
            for i, r in enumerate(d.iter_rows(named=True)):
                os_ = [o for o in offers.get(i, []) if abs(o["line"] - r["line"]) < 1e-9]
                bo = max(os_, key=lambda o: o["over"], default=None)
                bu = max(os_, key=lambda o: o["under"], default=None)
                side, units, flags = rule6(r["rec_mean"], r["line"], r["p_model"], r["p_over_power"], float(pb[i]),
                                           bo["over"] if bo else None, bu["under"] if bu else None)
                ev_o = float(pb[i] * (bo["over"] - 1) - (1 - pb[i])) if bo else None
                ev_u = float((1 - pb[i]) * (bu["under"] - 1) - pb[i]) if bu else None
                flags["ev_only"] = False
                if not units:                     # rule 7: no rule-6 bet, but blended EV 10-20% on the better side
                    best = max([(e, sd) for e, sd in ((ev_o, "over"), (ev_u, "under")) if e is not None], default=None)
                    if best and EV_ONLY_MIN <= best[0] <= EV_ONLY_MAX:
                        side, units, flags["ev_only"] = best[1], EV_ONLY_UNITS, True
                flags["ev_floor_dropped"] = False
                if units and key >= RULE8_FROM:   # rule 8: every bet needs a blended EV of 0% or more
                    ev_side = ev_o if side == "over" else ev_u
                    if ev_side is None or ev_side < 0:
                        side, units, flags["ev_floor_dropped"] = None, 0, True
                pick = {"line": r["line"], "n_books": r["n_books"], "mkt_over": round(float(r["p_over_power"]), 4),
                        "model_over": round(float(r["p_model"]), 4), "blend_over": round(float(pb[i]), 4),
                        "best_over": bo["over"] if bo else None, "best_over_book": bo["book"] if bo else None,
                        "best_under": bu["under"] if bu else None, "best_under_book": bu["book"] if bu else None,
                        "ev_over": None if ev_o is None else round(ev_o, 4), "ev_under": None if ev_u is None else round(ev_u, 4),
                        "lean": "over" if (ev_o or -9) >= (ev_u or -9) else "under",
                        "pick": side, "units": units, **flags,
                        "price": (bo["over"] if side == "over" else bu["under"]) if side and (bo if side == "over" else bu) else None,
                        "book": (bo["book"] if side == "over" else bu["book"]) if side and (bo if side == "over" else bu) else None,
                        "snapshot": r["snapshot"], "snapshot_utc": r["snapshot_utc"], "offers": offers.get(i, []),
                        "provisional": (r["game_id"], r["gsis_id"]) in provisional,
                        "late_odds": r["game_id"] in late}
                props[(r["game_id"], r["gsis_id"])] = pick

    # ---- assemble
    out_games = []
    new_ledger = {}
    for g in G.iter_rows(named=True):
        gid = g["game_id"]
        status = "final" if g["played"] else ("started" if g["kickoff_et"] <= now else "upcoming")
        sc = scores.get(gid)
        sp = g["spread_line"]
        row = {"game_id": gid, "kickoff_et": g["kickoff_et"], "home": g["home_team"], "away": g["away_team"], "status": status,
               "spread_home": sp, "total": g["total_line"], "home_score": g["home_score"], "away_score": g["away_score"], "teams": {}}
        if sc is not None:
            mg = sc[:, 0] - sc[:, 1]
            row.update({"sim_home": sc[:N_SCORES, 0].astype(int).tolist(), "sim_away": sc[:N_SCORES, 1].astype(int).tolist(),
                        "sim_home_pts": round(float(sc[:, 0].mean()), 2), "sim_away_pts": round(float(sc[:, 1].mean()), 2),
                        "p_home_win": round(float((mg > 0).mean() + 0.5 * (mg == 0).mean()), 4)})
            if sp is not None:
                row.update({"p_home_cover": round(float((mg > sp).mean()), 4), "p_away_cover": round(float((mg < sp).mean()), 4),
                            "p_cover_push": round(float((mg == sp).mean()), 4)})
            if g["total_line"] is not None:
                tot = sc[:, 0] + sc[:, 1]
                row.update({"p_over_total": round(float((tot > g["total_line"]).mean()), 4)})
        dec = lambda a: None if a is None else round(1 + a / 100 if a > 0 else 1 + 100 / -a, 4)
        nv = lambda a, b: None if not (a and b) else round((1 / a) / (1 / a + 1 / b), 4)
        mk = {"type": g["game_type"], "div": bool(g["div_game"]), "prime": bool(g["primetime"]), "indoor": bool(g["indoor"]),
              "neutral": bool(g["neutral"]), "wind": None if g["wx_wind_mph"] is None else round(float(g["wx_wind_mph"]), 1),
              "temp": None if g["wx_temp_f"] is None else round(float(g["wx_temp_f"]), 1),
              "rest_h": g["home_rest"], "rest_a": g["away_rest"],
              "d_home": dec(g["home_spread_odds"]), "d_away": dec(g["away_spread_odds"]), "d_over": dec(g["over_odds"]),
              "d_under": dec(g["under_odds"]), "d_hml": dec(g["home_moneyline"]), "d_aml": dec(g["away_moneyline"])}
        mk.update({"k_home_cover": nv(mk["d_home"], mk["d_away"]), "k_over": nv(mk["d_over"], mk["d_under"]),
                   "k_home_win": nv(mk["d_hml"], mk["d_aml"])})
        if sc is not None:
            mg, tot = sc[:, 0] - sc[:, 1], sc[:, 0] + sc[:, 1]
            if sp is not None:
                ph, pa = (mg > sp).mean(), (mg < sp).mean()
                mk["m_home_cover"] = round(float(ph / (ph + pa)), 4) if ph + pa else None
            if g["total_line"] is not None:
                po, pu = (tot > g["total_line"]).mean(), (tot < g["total_line"]).mean()
                mk["m_over"] = round(float(po / (po + pu)), 4) if po + pu else None
            mk["m_home_win"] = row.get("p_home_win")
            mk["sim_margin"], mk["sim_total"] = round(float(mg.mean()), 2), round(float(tot.mean()), 2)
        ol, osc = own_lines.get(gid), own_scores.get(gid)
        if ol is not None and ol["model_margin"] is not None and osc is not None:
            omg, otot = osc[:, 0] - osc[:, 1], osc[:, 0] + osc[:, 1]
            mk.update({"o_margin": round(float(ol["model_margin"]), 2), "o_total": round(float(ol["model_total"]), 2),
                       "o_home_win": round(float((omg > 0).mean() + 0.5 * (omg == 0).mean()), 4),
                       "o_sim_margin": round(float(omg.mean()), 2), "o_sim_total": round(float(otot.mean()), 2)})
            if sp is not None:
                ph, pa = (omg > sp).mean(), (omg < sp).mean()
                mk["o_home_cover"] = round(float(ph / (ph + pa)), 4) if ph + pa else None
            if g["total_line"] is not None:
                po, pu = (otot > g["total_line"]).mean(), (otot < g["total_line"]).mean()
                mk["o_over"] = round(float(po / (po + pu)), 4) if po + pu else None
        row["mk"] = mk
        for side, team in (("home", g["home_team"]), ("away", g["away_team"])):
            t = {"team": team}
            x = tgs.filter((pl.col("game_id") == gid) & (pl.col("team") == team))
            if x.height:
                st, pm = trim(x["plays_pmf"][0])
                t.update({"plays_mean": round(float(x["plays_mean"][0]), 1), "plays_start": st, "plays_pmf": pm})
            v = vol.filter((pl.col("game_id") == gid) & (pl.col("team") == team))
            if v.height:
                for m in ("dropbacks", "targets"):
                    st, pm = trim(v[f"{m}_pmf"][0])
                    t.update({f"{m}_mean": round(float(v[f"{m}_mean"][0]), 1), f"{m}_start": st, f"{m}_pmf": pm})
            q = tg.filter((pl.col("game_id") == gid) & (pl.col("team") == team))
            if q.height:
                r = q.row(0, named=True)
                t["qb"] = names.get(r.get("qb_id"), "unknown")
                if r.get("qb_actual") and r.get("qb_actual") != r.get("qb_id"):
                    t["qb_actual"] = names.get(r["qb_actual"], "unknown")
                if g["played"]:
                    for m in ("plays", "dropbacks", "targets"):
                        t[f"{m}_actual"] = r.get(m)
            players = []
            for r in P.filter((pl.col("game_id") == gid) & (pl.col("team") == team)).sort("mean_if_plays", descending=True).iter_rows(named=True):
                pk = props.get((gid, r["gsis_id"]))
                if r["mean_if_plays"] < 0.5 and pk is None and not (r["a_tgt"] or 0):
                    continue
                ts, tp = trim(r["pmf_if_plays"])
                pl_ = {"gsis_id": r["gsis_id"], "player": r["player_name"], "position": r["position"], "status": "" if r["rs"] in (None, "None") else r["rs"],
                       "p_plays": round(float(r["p_avail"]), 3), "tgt_mean": round(float(r["mean_if_plays"]), 2),
                       "tgt_start": ts, "tgt_pmf": tp}
                if r["rpmf"] is not None:
                    rs_, rp = trim(r["rpmf"])
                    pl_.update({"rec_mean": round(float(r["rec_mean"]), 2), "rec_sd": round(float(r["rec_sd"]), 2),
                                "catch_prob": round(float(r["catch_prob"]), 3), "rec_start": rs_, "rec_pmf": rp})
                if r["a_rec"] is not None:
                    pl_.update({"tgt_actual": int(r["a_tgt"]), "rec_actual": int(r["a_rec"])})
                elif g["played"]:
                    pl_["did_not_play"] = True
                if pk and pl_["status"] == "Out" and r["a_rec"] is None:
                    # ruled out (official report or your player_overrides.csv): no pick; a bet would be void
                    pk = {**pk, "pick": None, "units": 0, "price": None, "book": None, "ruled_out": True}
                started = (g["kickoff_et"] or "9999") <= now
                led = ledger.get(gid)
                if started and led is not None:
                    old_pk = led["props"].get(r["gsis_id"])          # locked before kickoff: never recomputed
                    pk = dict(old_pk) if old_pk else None
                elif pk is not None and (not started or not a.week):
                    rec_ = new_ledger.setdefault(gid, {"locked_at": now, "source": "pre-kickoff run" if not started
                                                        else "first run after kickoff (no earlier record)", "props": {}})
                    rec_["props"][r["gsis_id"]] = {k: v for k, v in pk.items() if k not in ("result", "profit")}
                if pk:
                    if r["a_rec"] is not None and pk["pick"]:
                        y, L = r["a_rec"], pk["line"]
                        won = y > L if pk["pick"] == "over" else y < L
                        pk["result"] = "push" if y == L else ("won" if won else "lost")  # (graded again by grade() for archived games)
                        pk["profit"] = 0.0 if y == L else round(pk["units"] * ((pk["price"] - 1) if won else -1), 3)
                    elif g["played"] and pk["pick"]:
                        pk["result"] = "void"
                        pk["profit"] = 0.0
                    pl_["prop"] = pk
                players.append(pl_)
            t["players"] = players
            row["teams"][side] = t
        ap = ARCHIVE / f"{gid}.json"
        if (g["kickoff_et"] or "9999") > now:
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            ap.write_text(json.dumps(strip_outcomes(row)), encoding="utf-8")     # latest pre-kickoff run wins
        elif ap.exists():
            row = from_archive(json.loads(ap.read_text(encoding="utf-8")), row)
        out_games.append(row)
    for gid_, rec_ in new_ledger.items():
        if gid_ not in ledger or rec_["source"] == "pre-kickoff run":
            ledger[gid_] = rec_
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger), encoding="utf-8")
    board = {"kind": "week_board", "made_at_et": now, "season": s, "week": w, "blend": blend,
             "settings": {"BOOKS": mp.BOOKS, "rule": "rule 8" if key >= RULE8_FROM else "rule 7"}, "games": out_games,
             "record": live_record(ledger, now)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "week_board.json").write_text(json.dumps(board), encoding="utf-8")
    n_props = sum(1 for g in out_games for t in g["teams"].values() for p in t["players"] if "prop" in p)
    n_bets = sum(1 for g in out_games for t in g["teams"].values() for p in t["players"] if p.get("prop", {}).get("units"))
    print(f"week_board.json: {s} week {w}, {len(out_games)} games, {n_props} props with odds, {n_bets} {'rule-8' if key >= RULE8_FROM else 'rule-7'} picks "
          f"-> load data/picks/week_board.json on the simulator's This week page")
    rec = board["record"]
    done = [r for r in rec if r["result"] in ("won", "lost", "push")]
    if rec:
        print(f"live record (bets locked before kickoff): {len(rec)} bets, {len(done)} settled, "
              f"{sum(r['profit'] for r in done):+.2f}u on {sum(r['units'] for r in done)}u")


if __name__ == "__main__":
    main()
