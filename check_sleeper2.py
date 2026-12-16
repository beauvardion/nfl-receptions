import gzip, json, collections
import polars as pl

for s in (2016, 2019, 2025):
    js = json.load(gzip.open(f"data/raw/sleeper/projections/raw/{s}/regular_01.json.gz", "rt"))
    items = js if isinstance(js, list) else [{"stats": v} for v in js.values()]
    stats = [it.get("stats") or {} for it in items]
    keys = collections.Counter(k for st in stats for k in st)
    nonzero = sum(1 for st in stats if any(isinstance(v, (int, float)) and v != 0 for v in st.values()))
    print(f"\n{s} week 1: {len(items)} players | non-empty stats: {sum(1 for st in stats if st)}"
          f" | any non-zero number: {nonzero}")
    print("  most common keys:", keys.most_common(12))
    print("  sample stats:", [st for st in stats if st][:2])

m = pl.read_csv("data/manifest.csv", infer_schema_length=0)
print("\nLast run notes:")
for r in m.filter(pl.col("source") == "sleeper_projections").tail(11).iter_rows(named=True):
    print(" ", r["part"], (r["note"] or "")[:70])