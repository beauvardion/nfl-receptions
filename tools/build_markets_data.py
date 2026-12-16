"""explorer_markets.json: one row per played game 2017-2026 for the simulator's 'Spreads & totals' page.
Model probabilities come from all 500 Phase 3 simulations of each game (made with data before the game;
2018-2021 were used to tune the simulator, 2022+ never were). Market = closing line and closing prices
(nflverse schedules), with the books' margin removed for the market %."""
import json, sys
from pathlib import Path
import numpy as np, polars as pl
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "_site" / "data"; OUT.mkdir(parents=True, exist_ok=True)
sch = pl.read_parquet(ROOT / "data/raw/nflverse/schedules/schedules.parquet").select(
    "game_id", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds")
g = (pl.read_parquet(ROOT / "data/features/games.parquet").filter(pl.col("played"))
     .join(sch, on="game_id", how="left"))
tg = pl.read_parquet(ROOT / "data/features/team_games.parquet").select("game_id", "team", "qb_id", "qb_actual")
qbwrong = {r[0] for r in tg.filter(pl.col("qb_actual").is_not_null() & (pl.col("qb_actual") != pl.col("qb_id"))).iter_rows()}
dec = lambda a: None if a is None else (1 + a / 100 if a > 0 else 1 + 100 / -a)
r4 = lambda x: None if x is None else round(float(x), 4)
strength = {r["game_id"]: r for r in pl.read_parquet(ROOT / "data/strength/game_strength.parquet").select(
    "game_id", "model_margin", "model_total").iter_rows(named=True)}


def own(r, zm, idm, sp, T):
    """The model's own view (Phase 9): its spread and total, and chances from simulations scaled to them."""
    st = strength.get(r["game_id"])
    if zm is None or r["game_id"] not in idm or st is None or st["model_margin"] is None:
        return {}
    A = zm["score"][idm[r["game_id"]]].astype(float); mg = A[:, 0] - A[:, 1]; tot = A.sum(1)
    ph, pa = (mg > sp).mean(), (mg < sp).mean(); po, pu = (tot > T).mean(), (tot < T).mean()
    return {"o_margin": round(float(st["model_margin"]), 2), "o_total": round(float(st["model_total"]), 2),
            "o_home_cover": r4(ph / (ph + pa)) if ph + pa else None, "o_over": r4(po / (po + pu)) if po + pu else None,
            "o_home_win": r4((mg > 0).mean() + 0.5 * (mg == 0).mean()),
            "o_sim_margin": round(float(mg.mean()), 2), "o_sim_total": round(float(tot.mean()), 2)}


rows = []
for s in range(2017, 2027):
    z = np.load(ROOT / f"data/sim/sims_{s}.npz"); idx = {str(x): i for i, x in enumerate(z["game_id"])}
    zm_path = ROOT / f"data/sim_model/sims_{s}.npz"           # Phase 9: the model's own numbers
    zm = np.load(zm_path) if zm_path.exists() else None
    idm = {str(x): i for i, x in enumerate(zm["game_id"])} if zm is not None else {}
    for r in g.filter(pl.col("season") == s).sort("gameday", "game_id").iter_rows(named=True):
        if r["game_id"] not in idx or r["spread_line"] is None: continue
        A = z["score"][idx[r["game_id"]]].astype(float); mg = A[:, 0] - A[:, 1]; tot = A.sum(1)
        sp, T = r["spread_line"], r["total_line"]
        dh, da, do, du = dec(r["home_spread_odds"]), dec(r["away_spread_odds"]), dec(r["over_odds"]), dec(r["under_odds"])
        mh, ma = dec(r["home_moneyline"]), dec(r["away_moneyline"])
        nv = lambda a, b: None if not (a and b) else (1 / a) / (1 / a + 1 / b)
        ph, pa = (mg > sp).mean(), (mg < sp).mean(); po, pu = (tot > T).mean(), (tot < T).mean()
        rows.append({
            "game_id": r["game_id"], "season": s, "week": r["week"], "type": r["game_type"], "date": r["gameday"],
            "home": r["home_team"], "away": r["away_team"], "hs": r["home_score"], "as": r["away_score"],
            "spread": sp, "total": T,                                  # spread > 0: home favored by that many
            "m_home_cover": r4(ph / (ph + pa)) if ph + pa else None,   # model, pushes left out
            "m_spread_push": r4((mg == sp).mean()),
            "m_over": r4(po / (po + pu)) if po + pu else None, "m_total_push": r4((tot == T).mean()),
            "m_home_win": r4((mg > 0).mean() + 0.5 * (mg == 0).mean()),
            "sim_margin": round(float(mg.mean()), 2), "sim_total": round(float(tot.mean()), 2),
            "sim_margin_med": float(np.median(mg)), "sim_total_med": float(np.median(tot)),
            "d_home": r4(dh), "d_away": r4(da), "d_over": r4(do), "d_under": r4(du), "d_hml": r4(mh), "d_aml": r4(ma),
            "k_home_cover": r4(nv(dh, da)), "k_over": r4(nv(do, du)), "k_home_win": r4(nv(mh, ma)),
            "div": bool(r["div_game"]), "prime": bool(r["primetime"]), "indoor": bool(r["indoor"]), "neutral": bool(r["neutral"]),
            "wind": None if r["wx_wind_mph"] is None else round(float(r["wx_wind_mph"]), 1),
            "temp": None if r["wx_temp_f"] is None else round(float(r["wx_temp_f"]), 1),
            "rest_h": r["home_rest"], "rest_a": r["away_rest"],
            "qb_wrong": r["game_id"] in qbwrong, **own(r, zm, idm, sp, T)})
meta = [{"label": "build_markets_data.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"}]
(OUT / "explorer_markets.json").write_text(json.dumps({"rows": rows, "meta": meta}))
print(len(rows), "games", sum(r["d_home"] is None for r in rows), "missing spread prices", sum(r["wind"] is None for r in rows), "no wind")
