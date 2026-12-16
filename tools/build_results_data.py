"""explorer_props.json: every receptions prop with a morning market line (2024+), the model's forecast
made before inactives (Phase 7, if he plays), market no-vig probability, best and typical prices, and
the result. Voids (player did not play) are dropped: the bet would be refunded."""
import json, sys
from pathlib import Path
import numpy as np, polars as pl
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "_site" / "data"; OUT.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text()
con = pl.read_parquet(ROOT / "data/clean/odds/receptions_odds_consensus.parquet").filter(pl.col("snapshot") == "hist_morning")
lng = pl.read_parquet(ROOT / "data/clean/odds/receptions_odds_long.parquet").filter(pl.col("snapshot") == "hist_morning")
med = (lng.join(con.select("game_id", "gsis_id", pl.col("line").alias("cl")), on=["game_id", "gsis_id"])
          .filter(pl.col("line") == pl.col("cl"))
          .group_by("game_id", "gsis_id").agg(pl.col("over_decimal").median().alias("med_over"), pl.col("under_decimal").median().alias("med_under")))
rec = pl.read_parquet(ROOT / "data/receptions/player_receptions.parquet").filter(pl.col("mode") == "B").select(
    "game_id", "gsis_id", "pmf", "rec_mean", "targets_mean", "catch_prob", "played", pl.col("receptions").alias("rec_actual"), "team")
pk = pl.read_parquet(ROOT / "data/picks/picks_backtest.parquet").select("game_id", "gsis_id", "p_blend", "qb_changed")
d = (con.join(rec, on=["game_id", "gsis_id"], how="inner").join(med, on=["game_id", "gsis_id"], how="left")
     .join(pk, on=["game_id", "gsis_id"], how="left"))
n_all = d.height
d = d.filter(pl.col("played") & pl.col("rec_actual").is_not_null())
rows = []
for r in d.iter_rows(named=True):
    p = np.asarray(r["pmf"], float); p /= p.sum(); F = np.cumsum(p); L = float(r["line"])
    if abs(L - round(L)) < 1e-9:
        k = int(round(L)); push = float(p[k]); under = float(F[k - 1]) if k > 0 else 0.0
    else:
        push = 0.0; under = float(F[int(np.floor(L))])
    over = max(0.0, 1 - under - push)
    y = int(r["rec_actual"])
    rows.append({"key": f"{r['game_id']}_{r['gsis_id']}", "season": r["season"], "week": r["week"], "game_id": r["game_id"],
                 "player": r["player"], "team": r["player_team"], "opp": r["opponent"], "position": r["position"],
                 "line": L, "n_books": r["n_books"], "sim_mean": round(float(r["rec_mean"]), 2),
                 "diff": round(float(r["rec_mean"]) - L, 2), "tgt_mean": round(float(r["targets_mean"]), 2),
                 "catch_prob": round(float(r["catch_prob"]), 3),
                 "p_over": round(over, 4), "p_under": round(under, 4), "p_push": round(push, 4),
                 "mkt_over": round(float(r["p_over_power"]), 4),
                 "b_over": None if r["p_blend"] is None else round(float(r["p_blend"]), 4),
                 "qb_changed": bool(r["qb_changed"]),
                 "best_over": round(float(r["best_over_decimal"]), 3), "best_under": round(float(r["best_under_decimal"]), 3),
                 "best_over_book": r["best_over_book"], "best_under_book": r["best_under_book"],
                 "med_over": None if r["med_over"] is None else round(float(r["med_over"]), 3),
                 "med_under": None if r["med_under"] is None else round(float(r["med_under"]), 3),
                 "actual": y, "result": "over" if y > L else ("under" if y < L else "push")})
meta = [{"label": "build_results_data.py", "value": CODE, "type": "code", "lang": "python"},
        {"label": "Input", "value": "data/clean/odds/receptions_odds_consensus.parquet and _long.parquet (morning snapshot), data/receptions/player_receptions.parquet (forecast B)"}]
(OUT / "explorer_props.json").write_text(json.dumps({"rows": rows, "meta": meta}))
print(n_all, "props matched,", len(rows), "after dropping voids")
