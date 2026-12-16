"""Builds the three data files behind the simulation explorer page from the model outputs:
  explorer_games.json       one row per game (2025-2026): result, market line, win probability,
                            and 200 simulated final scores (Phase 3)
  explorer_team_games.json  one row per team-game: actual plays / dropbacks / targets and the
                            model's forecast distribution for each (Phase 3 plays, Phase 4 volume)
  explorer_players.json     one row per rostered WR/TE/RB per game (2025-2026): chance he plays, his
                            target and receptions distributions IF HE PLAYS (Phases 5 and 7, made
                            before inactives), the market line, and what actually happened
  explorer_calibration.json held-out 2022+: where actual results landed inside their forecast
                            distributions (randomised PIT deciles) and win-probability calibration"""
import json, sys
from pathlib import Path
import numpy as np, polars as pl
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import model_game_sim as gs
OUT = ROOT / "_site" / "data"; OUT.mkdir(parents=True, exist_ok=True); SEASONS = (2025, 2026); N_SCORES = 200
CODE = Path(__file__).read_text()
meta = lambda inp: [{"label": "build_explorer_data.py", "value": CODE, "type": "code", "lang": "python"},
                    {"label": "Input", "value": inp}]

games = pl.read_parquet(ROOT / "data/features/games.parquet").filter(pl.col("played"))
sims = pl.read_parquet(ROOT / "data/sim/team_game_sims.parquet")
vol = pl.read_parquet(ROOT / "data/volume/team_volume.parquet")
tg = pl.read_parquet(ROOT / "data/features/team_games.parquet").select("game_id", "team", "plays", "dropbacks", "targets")
# QB per team-game: the PROJECTED starter the model used (depth chart + injury report, the day
# before), and who actually started if that was someone else
names = pl.read_parquet(ROOT / "data/raw/nflverse/players/players.parquet").select("gsis_id", "display_name").unique("gsis_id")
nm = {r[0]: r[1] for r in names.iter_rows()}
tgq = pl.read_parquet(ROOT / "data/features/team_games.parquet")
qb_of = {}
for r in tgq.select("game_id", "team", "qb_id", *(["qb_actual"] if "qb_actual" in tgq.columns else [])).iter_rows(named=True):
    proj = nm.get(r["qb_id"], "unknown")
    act = r.get("qb_actual")
    qb_of[(r["game_id"], r["team"])] = proj if (act is None or act == r["qb_id"]) else f"{proj} (projected; {nm.get(act, 'unknown')} started)"

def trim(p, lo_p=2e-4):
    p = np.asarray(p, float); p = p / p.sum()
    nz = np.flatnonzero(p > lo_p); a, b = nz[0], nz[-1] + 1
    q = p[a:b] / p[a:b].sum()
    return int(a), [round(float(x), 5) for x in q]

# ---- games
grows = []
for s in SEASONS:
    z = np.load(ROOT / f"data/sim/sims_{s}.npz"); idx = {str(g): i for i, g in enumerate(z["game_id"])}
    sc = z["score"]                                                    # (G, 500, 2): [home, away]
    for r in games.filter(pl.col("season") == s).sort("week", "gameday", "game_id").iter_rows(named=True):
        if r["game_id"] not in idx: continue
        h = sims.filter((pl.col("game_id") == r["game_id"]) & pl.col("is_home"))
        if h.height == 0: continue
        S = sc[idx[r["game_id"]], :N_SCORES]
        A = sc[idx[r["game_id"]]].astype(float)                       # all 500 simulated games
        mg, sp = A[:, 0] - A[:, 1], r["spread_line"]
        cov = {} if sp is None else {"p_home_cover": round(float((mg > sp).mean()), 4),
                                     "p_away_cover": round(float((mg < sp).mean()), 4),
                                     "p_cover_push": round(float((mg == sp).mean()), 4)}
        grows.append({"game_id": r["game_id"], "season": s, "week": r["week"], "home": r["home_team"], "away": r["away_team"],
                      "label": f"{s} wk {r['week']}: {r['away_team']} at {r['home_team']}",
                      "home_qb": qb_of.get((r["game_id"], r["home_team"]), "unknown"),
                      "away_qb": qb_of.get((r["game_id"], r["away_team"]), "unknown"),
                      "home_score": r["home_score"], "away_score": r["away_score"],
                      "market_spread_home": r["spread_line"], "market_total": r["total_line"],
                      "p_home_win": round(float(h["p_win"][0]), 4),
                      "sim_home_pts": round(float(h["sim_pts"][0]), 2), "sim_away_pts": round(float(h["sim_opp_pts"][0]), 2),
                      "sim_home": S[:, 0].tolist(), "sim_away": S[:, 1].tolist(), **cov})
gid = [g["game_id"] for g in grows]
(OUT / "explorer_games.json").write_text(json.dumps({"rows": grows, "meta": meta("data/sim/sims_<season>.npz, team_game_sims.parquet, features/games.parquet")}))

# ---- team-games
j = (sims.filter(pl.col("game_id").is_in(gid)).select("game_id", "team", "opponent", "is_home", "plays_pmf")
     .join(vol.select("game_id", "team", "dropbacks_pmf", "targets_pmf"), on=["game_id", "team"])
     .join(tg, on=["game_id", "team"]))
trows = []
for r in j.iter_rows(named=True):
    row = {"key": f"{r['game_id']}_{r['team']}", "game_id": r["game_id"], "team": r["team"], "opponent": r["opponent"],
           "is_home": r["is_home"], "plays": r["plays"], "dropbacks": r["dropbacks"], "targets": r["targets"]}
    for m in ("plays", "dropbacks", "targets"):
        p = np.asarray(r[f"{m}_pmf"], float); p /= p.sum(); r[m] = int(r[m]); row[m] = r[m]
        row[f"{m}_mean"] = round(float((p * np.arange(len(p))).sum()), 2)
        row[f"{m}_pct"] = round(float(p[:r[m]].sum() + 0.5 * p[r[m]]) * 100, 1)   # where the actual landed (mid-percentile)
        row[f"{m}_pmf_start"], row[f"{m}_pmf"] = trim(p)
    trows.append(row)
(OUT / "explorer_team_games.json").write_text(json.dumps({"rows": trows, "meta": meta("data/sim/team_game_sims.parquet, data/volume/team_volume.parquet, features/team_games.parquet")}))

# ---- players: forecast made before inactives, IF HE PLAYS (what a prop is priced on)
share = pl.read_parquet(ROOT / "data/share/player_targets.parquet").filter((pl.col("mode") == "B") & pl.col("game_id").is_in(gid))
pt = pl.read_parquet(ROOT / "data/features/player_games.parquet").filter(pl.col("played")).select("game_id", "gsis_id", pl.col("targets").alias("actual"))
share = share.join(pt, on=["game_id", "gsis_id"], how="left").filter((pl.col("mean_if_plays") >= 0.5) | (pl.col("actual").fill_null(0) > 0))
# receptions (Phase 7): same forecast, before inactives, if he plays
rec = pl.read_parquet(ROOT / "data/receptions/player_receptions.parquet").filter(pl.col("mode") == "B").select(
    "tg", "gsis_id", pl.col("pmf").alias("rec_pmf_full"), "rec_mean", "catch_prob", "receptions", "mkt_line", "mkt_p_over", "p_over_mkt")
share = share.join(rec, on=["tg", "gsis_id"], how="left")
prow = []
for r in share.sort("game_id", "team", "mean_if_plays", descending=[False, False, True]).iter_rows(named=True):
    p = np.asarray(r["pmf_if_plays"], float); p /= p.sum()
    a, q = trim(p)
    played = r["actual"] is not None
    row = {"key": f"{r['game_id']}_{r['team']}_{r['gsis_id']}", "game_id": r["game_id"], "team": r["team"], "gsis_id": r["gsis_id"],
           "player": r["player_name"], "position": r["position"], "status": r["rs"] if r["rs"] not in (None, "None") else "",
           "p_plays": round(float(r["p_avail"]), 3), "mean_if_plays": round(float(r["mean_if_plays"]), 2),
           "pmf_start": a, "pmf": q, "played": played, "actual": int(r["actual"]) if played else None,
           "pct": round(float(p[:int(r["actual"])].sum() + 0.5 * p[int(r["actual"])]) * 100, 1) if played else None}
    if r["rec_pmf_full"] is not None:
        pr = np.asarray(r["rec_pmf_full"], float); pr /= pr.sum()
        ra, rq = trim(pr)
        rec_act = int(r["receptions"]) if played and r["receptions"] is not None else None
        row.update({"rec_pmf_start": ra, "rec_pmf": rq, "rec_mean": round(float(r["rec_mean"]), 2),
                    "catch_prob": round(float(r["catch_prob"]), 3), "rec_actual": rec_act,
                    "rec_pct": round(float(pr[:rec_act].sum() + 0.5 * pr[rec_act]) * 100, 1) if rec_act is not None else None,
                    "mkt_line": r["mkt_line"], "mkt_p_over": None if r["mkt_p_over"] is None else round(float(r["mkt_p_over"]), 3),
                    "model_p_over": None if r["p_over_mkt"] is None or r["mkt_line"] is None else round(float(r["p_over_mkt"]), 3)})
    prow.append(row)
(OUT / "explorer_players.json").write_text(json.dumps({"rows": prow, "meta": meta("data/share/player_targets.parquet (before-inactives forecasts), features/player_games.parquet")}))
print(len(prow), "player rows")

# ---- calibration (held-out 2022+, all played games)
ho = (sims.filter(pl.col("played") & (pl.col("season") >= 2022)).select("game_id", "team", "is_home", "p_win", "plays_pmf")
      .join(vol.select("game_id", "team", "dropbacks_pmf", "targets_pmf"), on=["game_id", "team"])
      .join(tg, on=["game_id", "team"]).drop_nulls(["plays", "dropbacks", "targets"]))
crow = []
for m, lab in (("plays", "Plays (Phase 3)"), ("dropbacks", "Dropbacks (Phase 4)"), ("targets", "Targets (Phase 4)")):
    P = np.array(ho[f"{m}_pmf"].to_list(), float); P /= P.sum(1, keepdims=True)
    sc = gs.score_pmfs(P, ho[m].to_numpy())
    for d, v in enumerate(sc["pit"]):
        crow.append({"kind": "pit", "measure": lab, "decile": f"{d*10}-{d*10+10}%", "share": round(float(v), 4), "n": ho.height,
                     "cover80": round(float(sc["cover80"]), 3)})
gm = games.filter(pl.col("season") >= 2022).select("game_id", "home_score", "away_score")
hw = ho.filter(pl.col("is_home")).join(gm, on="game_id").with_columns(
    (pl.when(pl.col("home_score") > pl.col("away_score")).then(1.0).when(pl.col("home_score") == pl.col("away_score")).then(0.5).otherwise(0.0)).alias("won"))
edges = np.arange(0, 1.01, 0.1)
for a, b in zip(edges[:-1], edges[1:]):
    x = hw.filter((pl.col("p_win") >= a) & (pl.col("p_win") < (b if b < 1 else 1.01)))
    if x.height:
        crow.append({"kind": "winprob", "bin": f"{int(a*100)}-{int(b*100)}%", "predicted": round(float(x["p_win"].mean()), 3),
                     "actual": round(float(x["won"].mean()), 3), "games": x.height})
(OUT / "explorer_calibration.json").write_text(json.dumps({"rows": crow, "meta": meta("held-out 2022+: team_game_sims.parquet, team_volume.parquet, team_games.parquet, games.parquet")}))
print(len(grows), "games", len(trows), "team-games", len(crow), "calibration rows")
