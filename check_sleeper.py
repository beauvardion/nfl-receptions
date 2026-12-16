import polars as pl

for s in (2016, 2020, 2025, 2026):
    d = pl.read_parquet(f"data/raw/sleeper/projections/sleeper_projections_{s}.parquet")
    rec = pl.col("proj_rec").cast(pl.Float64, strict=False) if "proj_rec" in d.columns else None
    has = d.filter(rec > 0) if rec is not None else d.head(0)
    print(s, f"{d.height:,} rows | rows with projected catches: {has.height:,} | weeks:",
          has["week"].unique().sort().to_list())

# A known case: Antonio Brown, Week 1 of 2016 (Steelers at Washington)
d = pl.read_parquet("data/raw/sleeper/projections/sleeper_projections_2016.parquet")
cols = [c for c in ["season", "week", "team", "opponent", "company", "proj_rec", "proj_rec_tgt", "proj_rec_yd"]
        if c in d.columns]
print(d.filter((pl.col("week") == 1) & (pl.col("player_first_name") == "Antonio")
               & (pl.col("player_last_name") == "Brown")).select(cols))