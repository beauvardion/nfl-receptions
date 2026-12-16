# =============================================================================
#  NFL RECEPTIONS MODEL - BUILD FEATURE TABLES
#
#  WHAT IT DOES
#    Turns the raw data (data/raw/...) into modelling tables where EVERY feature
#    for a game is computed only from information available before that game.
#
#    1. Base tables (what happened):  games, team-games, player-games
#    2. Bayesian rolling player rates (target share, targets per route, route
#       participation, snap share, catch rate over expected, aDOT), shrunk toward
#       position priors fitted only on earlier seasons
#    3. Team rolling rates (offense and defense) and opponent-adjusted team
#       effects from rolling ridge regressions, tuned by forward-chaining CV
#    4. Context: QB quality and changes, vacated targets, injury report,
#       rest/travel/time zone, weather, market lines
#    5. Validation: leakage test, coverage, route-estimate accuracy, a sanity
#       baseline, and a feature dictionary saying when each feature is known
#
#  RUN (from the project folder, after nfl_data_ingest.py and clean_odds.py)
#    .venv\Scripts\python.exe build_features.py
#    .venv\Scripts\python.exe build_features.py --leakage-test 2025-11-01
#    .venv\Scripts\python.exe build_features.py --skip-cv     (reuse tuned ridge settings)
#
#  OUTPUT (data/features/)
#    games.parquet            one row per game (context: market, weather, venue)
#    team_games.parquet       one row per team-game: outcomes + pregame team features
#    player_games.parquet     one row per player-game: outcomes + all pregame features
#                             (THE modelling table)
#    feature_dictionary.csv   every column: group, description, when it is known
#    priors.csv               the Bayesian priors used, by season and position
#    ridge_params.json        tuned ridge settings per team metric
#    validation_report.txt    all checks from this run
# =============================================================================

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
RAW = HERE / "data" / "raw"
REF = HERE / "data" / "reference"
SNAP = HERE / "data" / "snapshots"
CLEAN_ODDS = HERE / "data" / "clean" / "odds" / "receptions_odds_consensus.parquet"
OUT = HERE / "data" / "features"
ET = ZoneInfo("America/New_York")

FIRST_SEASON = 2016
HALF_LIVES = (3, 8, 20)          # weeks; short / medium / long memory
SLOTS_PER_SEASON = 23            # weeks 1-22 + 1 spare
OFFSEASON_GAP = 10               # extra "weeks" of decay across an offseason
SKILL = ["WR", "TE", "RB"]       # FB is folded into RB
NEVER_RECEIVER = ["QB", "T", "G", "C", "OL", "OT", "OG", "LS", "K", "P"]   # on field for dropbacks, never routes
TWO_WAY = ["CB", "DB", "S", "SS", "FS", "ATH"]   # can line up at WR (e.g. Travis Hunter)
ENTRY_FADE_GAMES = 24.0          # newcomer prior fades to the veteran prior (w = c / (c + career games)); tuned: 2, 8, 24
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
CUTOFF = None                    # set by --leakage-test: pretend today is this date

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def sdiv(a, b):
    """a / b, but null when b is 0 (avoids NaN/inf poisoning later sums)."""
    return pl.when(b > 1e-9).then(a / b).otherwise(None)


def fix_team(col):
    return pl.col(col).replace(FRANCHISE)


def week_index(season_col="season", week_col="week"):
    """A global clock in weeks. Seasons are separated by an offseason gap, so a
    decay of 'h weeks' also discounts last season's data appropriately."""
    return ((pl.col(season_col) - FIRST_SEASON) * (SLOTS_PER_SEASON + OFFSEASON_GAP)
            + pl.col(week_col)).cast(pl.Float64)


def read_seasons(name, seasons, folder=None):
    folder = folder or (NFLV / name)
    frames = [pl.read_parquet(p) for s in seasons for p in [folder / f"{name}_{s}.parquet"] if p.exists()]
    return norm_keys(pl.concat(frames, how="diagonal_relaxed")) if frames else None


def norm_keys(df):
    """Join keys must have identical types everywhere (Polars 2 will not guess)."""
    casts = [pl.col(c).cast(pl.Int32, strict=False) for c in ("season", "week") if c in df.columns]
    return df.with_columns(casts) if casts else df


# ============================================================================ 1. games
def load_games():
    sched = norm_keys(pl.read_parquet(NFLV / "schedules" / "schedules.parquet")).filter(pl.col("season") >= FIRST_SEASON)
    sched = sched.with_columns(fix_team("home_team"), fix_team("away_team"))
    if CUTOFF:   # leakage test: results after the cutoff are unknown
        future = pl.col("gameday") >= CUTOFF
        sched = sched.with_columns([pl.when(future).then(None).otherwise(pl.col(c)).alias(c)
                                    for c in ("result", "home_score", "away_score", "total", "overtime")])
    gv_path = REF / "game_venues.parquet"
    gv = pl.read_parquet(gv_path) if gv_path.exists() else None
    g = sched.select("game_id", "season", "week", "game_type", "gameday", "weekday", "gametime",
                     "home_team", "away_team", "home_score", "away_score", "result", "location",
                     "spread_line", "total_line", "home_rest", "away_rest", "div_game", "roof", "surface",
                     "home_moneyline", "away_moneyline")
    if gv is not None:
        g = g.join(gv.select("game_id", "kickoff_utc", "venue", "lat", "lon", "country", "venue_roof_type"),
                   on="game_id", how="left")
    for c in ("kickoff_utc", "venue", "country", "venue_roof_type"):
        if c not in g.columns:
            g = g.with_columns(pl.lit(None, pl.Utf8).alias(c))
    g = g.with_columns(
        week_index().alias("wi"),
        pl.col("result").is_not_null().alias("played"),
        (pl.col("location") == "Neutral").alias("neutral"),
        (pl.col("gametime").str.slice(0, 2).cast(pl.Int32, strict=False) >= 19).alias("primetime"),
        (pl.col("country").fill_null("USA") != "USA").alias("international"),
        # indoor = dome, or retractable roof closed
        (pl.col("roof").is_in(["dome", "closed"]) | (pl.col("venue_roof_type") == "dome")).alias("indoor"),
    )
    for c in ("kickoff_utc", "venue", "country", "venue_roof_type"):
        if c not in g.columns:
            g = g.with_columns(pl.lit(None, pl.Utf8).alias(c))
    for c in ("lat", "lon"):
        if c not in g.columns:
            g = g.with_columns(pl.lit(None, pl.Float64).alias(c))
    g = g.join(load_weather(), on="game_id", how="left")
    for c in ("wx_wind_mph", "wx_gust_mph", "wx_precip_in", "wx_snow_in", "wx_temp_f"):
        if c not in g.columns:
            g = g.with_columns(pl.lit(None, pl.Float64).alias(c))
    if "wx_source" not in g.columns:
        g = g.with_columns(pl.lit(None, pl.Utf8).alias("wx_source"))
    return g.sort("gameday", "gametime", "game_id")


def load_weather():
    """Pregame-knowable weather: archived forecast (2022+) > live forecast snapshot > actual."""
    out = []
    for kind in ("weather_forecast_archive", "weather_actual"):
        p = RAW / "weather" / kind / f"{kind}_by_game.parquet"
        if p.exists():
            w = pl.read_parquet(p)
            cols = {"wind_speed_10m_game_mean": "wx_wind_mph", "wind_gusts_10m_game_max": "wx_gust_mph",
                    "precipitation_game_total": "wx_precip_in", "snowfall_game_total": "wx_snow_in",
                    "temperature_2m_at_kickoff": "wx_temp_f", "relative_humidity_2m_at_kickoff": "wx_humidity"}
            keep = ["game_id"] + [c for c in cols if c in w.columns]
            out.append(w.select(keep).rename({k: v for k, v in cols.items() if k in keep})
                       .with_columns(pl.lit(kind.replace("weather_", "")).alias("wx_source")))
    snaps = sorted((SNAP / "weather_forecasts").glob("*.parquet")) if (SNAP / "weather_forecasts").exists() else []
    if snaps:
        f = pl.concat([pl.read_parquet(s) for s in snaps], how="diagonal_relaxed")
        f = f.filter(pl.col("forecast_made_utc") == pl.col("forecast_made_utc").max().over("game_id"))
        during = f.filter(pl.col("hours_from_kickoff").is_between(-0.5, 3.5))
        fs = during.group_by("game_id").agg(
            pl.col("wind_speed_10m").cast(pl.Float64).mean().alias("wx_wind_mph"),
            pl.col("wind_gusts_10m").cast(pl.Float64).max().alias("wx_gust_mph"),
            pl.col("precipitation").cast(pl.Float64).sum().alias("wx_precip_in"),
            pl.col("snowfall").cast(pl.Float64).sum().alias("wx_snow_in"),
            pl.col("temperature_2m").cast(pl.Float64).first().alias("wx_temp_f"),
        ).with_columns(pl.lit("forecast_snapshot").alias("wx_source"))
        out.insert(1, fs)
    if not out:
        return pl.DataFrame({"game_id": []}, schema={"game_id": pl.Utf8})
    w = pl.concat(out, how="diagonal_relaxed")
    return w.unique("game_id", keep="first")      # priority order as listed above


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def team_game_context(games):
    """Two rows per game (one per team) with everything known before kickoff."""
    home = games.select(
        "game_id", "season", "week", "wi", "game_type", "gameday", "gametime", "played",
        pl.col("home_team").alias("team"), pl.col("away_team").alias("opponent"),
        pl.lit(True).alias("is_home"), pl.col("spread_line").alias("spread"),
        pl.col("home_rest").alias("rest_days"), pl.col("away_rest").alias("opp_rest_days"),
        pl.col("home_score").alias("points"), pl.col("away_score").alias("points_allowed"))
    away = games.select(
        "game_id", "season", "week", "wi", "game_type", "gameday", "gametime", "played",
        pl.col("away_team").alias("team"), pl.col("home_team").alias("opponent"),
        pl.lit(False).alias("is_home"), (-pl.col("spread_line")).alias("spread"),
        pl.col("away_rest").alias("rest_days"), pl.col("home_rest").alias("opp_rest_days"),
        pl.col("away_score").alias("points"), pl.col("home_score").alias("points_allowed"))
    t = pl.concat([home, away]).join(
        games.select("game_id", "total_line", "neutral", "div_game", "primetime", "international", "indoor",
                     "roof", "surface", "venue", "lat", "lon", "wx_wind_mph", "wx_gust_mph", "wx_precip_in",
                     "wx_snow_in", "wx_temp_f", "wx_source"), on="game_id", how="left")
    t = t.with_columns(
        (pl.col("total_line") / 2 + pl.col("spread") / 2).alias("implied_team_total"),
        (pl.col("total_line") / 2 - pl.col("spread") / 2).alias("implied_opp_total"),
        pl.when(pl.col("is_home") & ~pl.col("neutral")).then(1).when(pl.col("neutral")).then(0).otherwise(-1)
        .alias("home_sign"),
        (pl.col("rest_days") <= 5).alias("short_week"),
        (pl.col("rest_days") >= 13).alias("off_bye"),
        pl.when(pl.col("indoor")).then(0.0).otherwise(pl.col("wx_wind_mph")).alias("wind_effective"),
        pl.when(pl.col("indoor")).then(0.0).otherwise(pl.col("wx_precip_in")).alias("precip_effective"),
    )
    # travel: distance from the team's usual home stadium that season
    homes = (games.filter(~pl.col("neutral") & pl.col("lat").is_not_null())
             .group_by("season", "home_team", "venue").agg(pl.len().alias("_n"), pl.col("lat").first(), pl.col("lon").first())
             .sort("season", "home_team", "_n", "venue", descending=[False, False, True, False])
             .group_by("season", "home_team", maintain_order=True).first()
             .select("season", "home_team", pl.col("lat").alias("home_lat"), pl.col("lon").alias("home_lon"))
             .rename({"home_team": "team"}))
    t = t.join(homes, on=["season", "team"], how="left")
    km = haversine_km(t["home_lat"].to_numpy(), t["home_lon"].to_numpy(), t["lat"].to_numpy(), t["lon"].to_numpy())
    t = t.with_columns(pl.Series("travel_km", km).fill_nan(None),
                       ((pl.col("lon") - pl.col("home_lon")) / 15).round(1).alias("tz_shift_hours"))
    return t.drop("home_lat", "home_lon")


# ============================================================================ 2. play-by-play base
PBP_COLS = ["game_id", "play_id", "season", "week", "posteam", "defteam", "play_type", "qb_kneel", "qb_spike",
            "two_point_attempt", "qb_dropback", "pass_attempt", "sack", "qb_scramble", "complete_pass",
            "receiver_player_id", "passer_player_id", "rusher_player_id", "air_yards", "yards_gained", "cp", "cpoe",
            "xpass", "wp", "down", "half_seconds_remaining", "game_seconds_remaining", "fixed_drive", "epa",
            "yardline_100", "qtr"]


def load_pbp(seasons, games):
    frames = [pl.read_parquet(p, columns=PBP_COLS) for s in seasons
              for p in [NFLV / "pbp" / f"pbp_{s}.parquet"] if p.exists()]
    pbp = norm_keys(pl.concat(frames, how="diagonal_relaxed"))
    keep_games = games.filter(pl.col("played"))["game_id"]
    pbp = pbp.filter(pl.col("game_id").is_in(keep_games.implode()))
    return pbp.with_columns(fix_team("posteam"), fix_team("defteam"))


def scrimmage(pbp):
    """Real offensive snaps: runs and passes, no kneels, spikes or 2-point tries."""
    return pbp.filter(pl.col("play_type").is_in(["pass", "run"]) & (pl.col("qb_kneel").fill_null(0) == 0)
                      & (pl.col("qb_spike").fill_null(0) == 0) & (pl.col("two_point_attempt").fill_null(0) == 0)
                      & pl.col("posteam").is_not_null())


def player_positions(seasons):
    rw = read_seasons("rosters_weekly", seasons)
    rw = rw.with_columns(fix_team("team"), pl.col("position").replace({"FB": "RB"}))
    pos = rw.select("season", "week", "gsis_id", "team", "position", "pfr_id", "status", "full_name"
                    ).filter(pl.col("gsis_id").is_not_null())
    players = pl.read_parquet(NFLV / "players" / "players.parquet")
    pcol = "position" if "position" in players.columns else None
    fallback = players.select(pl.col("gsis_id"), pl.col(pcol).replace({"FB": "RB"}).alias("pos_fallback"),
                              pl.col("display_name").alias("name_fallback") if "display_name" in players.columns
                              else pl.lit(None).alias("name_fallback")).filter(pl.col("gsis_id").is_not_null()
                                                                              ).unique("gsis_id")
    return pos, fallback


def build_team_games(pbp, ctx):
    sc = scrimmage(pbp)
    # Missing completion probability (~10% of targets) is filled from a lookup by air-yards
    # bucket, built from the FIRST season only - a fill computed from all seasons would let
    # future data leak into every earlier game.
    bucket = (pl.col("air_yards").fill_null(5).clip(-10, 50) // 5).alias("ay_bucket")
    sc = sc.with_columns(bucket)
    lut = (sc.filter(pl.col("receiver_player_id").is_not_null() & pl.col("cp").is_not_null()
                     & (pl.col("season") == FIRST_SEASON))
           .group_by("ay_bucket").agg(pl.col("cp").mean().alias("cp_lut")))
    sc = sc.join(lut, on="ay_bucket", how="left")
    sc = sc.with_columns(
        pl.col("receiver_player_id").is_not_null().alias("is_target"),
        pl.coalesce("cp", "cp_lut", pl.lit(0.65)).alias("cp_f"),
        (pl.col("wp").is_between(0.2, 0.8) & (pl.col("half_seconds_remaining") > 120)
         & pl.col("down").cast(pl.Int64).is_in([1, 2, 3])).alias("neutral"),
    ).sort("game_id", "play_id")
    # seconds until this team's next snap in the same drive (pace)
    sc = sc.with_columns((pl.col("game_seconds_remaining")
                          - pl.col("game_seconds_remaining").shift(-1).over("game_id", "posteam", "fixed_drive"))
                         .alias("secs_to_next"))
    sc = sc.with_columns(pl.when(pl.col("neutral") & pl.col("secs_to_next").is_between(0, 60))
                         .then(pl.col("secs_to_next")).otherwise(None).alias("secs_neutral"))
    drives = (pbp.filter(pl.col("posteam").is_not_null() & pl.col("play_type").is_in(
        ["pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play"]))
              .group_by("game_id", "posteam").agg(pl.col("fixed_drive").n_unique().alias("drives")))
    ot = pbp.group_by("game_id").agg((pl.col("qtr").max() >= 5).alias("overtime_played"))
    off = sc.group_by("game_id", "posteam").agg(
        pl.len().alias("plays"),
        pl.col("qb_dropback").sum().alias("dropbacks"),
        ((pl.col("pass_attempt") == 1) & (pl.col("sack") == 0)).sum().alias("pass_attempts"),
        pl.col("sack").sum().alias("sacks"),
        pl.col("qb_scramble").sum().alias("scrambles"),
        pl.col("is_target").sum().alias("targets"),
        pl.col("complete_pass").filter(pl.col("is_target")).sum().alias("receptions"),
        pl.col("cp_f").filter(pl.col("is_target")).sum().alias("xrec"),
        pl.col("air_yards").filter(pl.col("is_target")).sum().alias("air_yards"),
        pl.col("neutral").sum().alias("neutral_plays"),
        pl.col("qb_dropback").filter(pl.col("neutral")).sum().alias("neutral_dropbacks"),
        pl.col("xpass").filter(pl.col("neutral")).sum().alias("neutral_xpass"),
        pl.col("secs_neutral").sum().alias("neutral_secs"),
        pl.col("secs_neutral").count().alias("neutral_secs_n"),
        pl.col("epa").sum().alias("epa_sum"),
        pl.col("epa").filter(pl.col("qb_dropback") == 1).sum().alias("epa_dropback_sum"),
        (pl.col("epa") > 0).sum().alias("successes"),
    ).rename({"posteam": "team"})
    off = off.join(drives.rename({"posteam": "team"}), on=["game_id", "team"], how="left")
    # starting QB = the QB on the team's first dropback (what is known before kickoff;
    # "most dropbacks" breaks ties arbitrarily when a starter is benched mid-game)
    qb = (sc.filter(pl.col("qb_dropback") == 1)
          .with_columns(pl.coalesce("passer_player_id", "rusher_player_id").alias("qb_id"))
          .filter(pl.col("qb_id").is_not_null())
          .sort("game_id", "posteam", "play_id")
          .group_by("game_id", "posteam", maintain_order=True).first()
          .select("game_id", pl.col("posteam").alias("team"), "qb_id"))
    off = off.join(qb, on=["game_id", "team"], how="left")
    tg = ctx.join(off, on=["game_id", "team"], how="left").join(ot, on="game_id", how="left")
    return tg, sc


def add_target_positions(tg, sc, pos, fallback):
    """Team targets by receiver position, offense and allowed by defense."""
    t = sc.filter(pl.col("is_target")).select("game_id", "season", "week", pl.col("posteam").alias("team"),
                                               pl.col("receiver_player_id").alias("gsis_id"))
    t = (t.join(pos.select("season", "week", "gsis_id", "position").unique(["season", "week", "gsis_id"]),
                on=["season", "week", "gsis_id"], how="left")
         .join(fallback, on="gsis_id", how="left")
         .with_columns(pl.coalesce("position", "pos_fallback").alias("pos")))
    by = t.group_by("game_id", "team").agg(
        (pl.col("pos") == "WR").sum().alias("targets_wr"),
        (pl.col("pos") == "TE").sum().alias("targets_te"),
        (pl.col("pos") == "RB").sum().alias("targets_rb"))
    tg = tg.join(by, on=["game_id", "team"], how="left")
    # mirror: what each team's DEFENSE allowed (the opponent's offense row)
    allow_cols = ["plays", "dropbacks", "targets", "receptions", "xrec", "air_yards", "neutral_plays",
                  "neutral_dropbacks", "neutral_xpass", "epa_sum", "targets_wr", "targets_te", "targets_rb",
                  "drives", "neutral_secs", "neutral_secs_n"]
    opp = tg.select(["game_id", pl.col("team").alias("opponent")] + [pl.col(c).alias(f"allowed_{c}") for c in allow_cols])
    return tg.join(opp, on=["game_id", "opponent"], how="left")


def build_player_games(pbp, sc, tg, pos, fallback, seasons, games):
    tgt = sc.filter(pl.col("is_target")).group_by("game_id", pl.col("posteam").alias("team"),
                                                  pl.col("receiver_player_id").alias("gsis_id")).agg(
        pl.len().alias("targets"),
        pl.col("complete_pass").sum().alias("receptions"),
        pl.col("yards_gained").filter(pl.col("complete_pass") == 1).sum().alias("rec_yards"),
        pl.col("air_yards").sum().alias("air_yards"),
        pl.col("cp_f").sum().alias("xrec"),
        (pl.col("yardline_100") <= 20).sum().alias("rz_targets"),
        (pl.col("air_yards") >= pl.col("yardline_100")).sum().alias("ez_targets"),
        (pl.col("air_yards") >= 20).sum().alias("deep_targets"),
        (pl.col("air_yards") < 0).sum().alias("behind_los_targets"),
        (pl.col("down") == 3).sum().alias("third_down_targets"),
        pl.col("neutral").sum().alias("neutral_targets"),
    )
    # routes = on the field for a dropback (participation data, 2016-2025)
    pfiles = [NFLV / "participation" / f"participation_{s}.parquet" for s in seasons]
    pframes = [pl.read_parquet(f, columns=["nflverse_game_id", "play_id", "offense_players"]) for f in pfiles if f.exists()]
    part = pl.concat(pframes, how="diagonal_relaxed") if pframes else None
    routes = None
    if part is not None:
        db = sc.filter(pl.col("qb_dropback") == 1).select("game_id", "play_id", "posteam")
        p = part.select(pl.col("nflverse_game_id").alias("game_id"), "play_id", "offense_players")
        p = db.join(p, on=["game_id", "play_id"], how="inner")
        tracked = p.group_by("game_id", "posteam").len().rename({"posteam": "team", "len": "team_dropbacks_tracked"})
        routes = (p.with_columns(pl.col("offense_players").str.split(";")).explode("offense_players")
                  .filter(pl.col("offense_players").str.len_chars() > 0)
                  .group_by("game_id", pl.col("posteam").alias("team"), pl.col("offense_players").alias("gsis_id"))
                  .len().rename({"len": "routes"}))
        routes = routes.join(tracked, on=["game_id", "team"], how="left")
    # snaps (PFR ids -> gsis via rosters)
    snaps = read_seasons("snap_counts", seasons)
    # PFR id -> gsis id. The players table (not time-dependent) is the authority; rosters
    # only fill gaps; any PFR id that maps to more than one player is dropped as ambiguous.
    players = pl.read_parquet(NFLV / "players" / "players.parquet")
    a = (players.select("gsis_id", "pfr_id") if "pfr_id" in players.columns
         else pl.DataFrame(schema={"gsis_id": pl.Utf8, "pfr_id": pl.Utf8})).drop_nulls().unique()
    b = pos.select("gsis_id", "pfr_id").drop_nulls().unique().filter(~pl.col("pfr_id").is_in(a["pfr_id"].implode()))
    pfr = pl.concat([a, b]).unique()
    pfr = pfr.filter(pl.col("pfr_id").is_unique())
    snaps = (snaps.with_columns(fix_team("team"))
             .join(pfr, left_on="pfr_player_id", right_on="pfr_id", how="inner")
             .select("game_id", "team", "gsis_id", "offense_snaps", "offense_pct")
             .filter(pl.col("game_id").is_in(sc["game_id"].unique().implode()))
             .unique(["game_id", "gsis_id"]))
    # Universe: anyone targeted, on the field for a dropback, or with an offensive snap.
    # Keyed by (game, player) ONLY. The team comes from the most reliable source:
    # play-by-play target team > participation (pbp possession team) > weekly roster > snap file.
    # (nflverse's snap file mislabels every player's team in Super Bowl LIII, for example.)
    srcs = [tgt.select("game_id", "gsis_id", pl.col("team").alias("_t1"))]
    if routes is not None:
        srcs.append(routes.select("game_id", "gsis_id", pl.col("team").alias("_t2")))
    srcs.append(snaps.filter(pl.col("offense_snaps") > 0).select("game_id", "gsis_id", pl.col("team").alias("_t4")))
    pg = srcs[0]
    for x in srcs[1:]:
        pg = pg.join(x, on=["game_id", "gsis_id"], how="full", coalesce=True)
    for c in ("_t1", "_t2", "_t4"):
        if c not in pg.columns:
            pg = pg.with_columns(pl.lit(None, pl.Utf8).alias(c))
    roster = (pos.select("season", "week", "gsis_id", pl.col("team").alias("_t3")).unique(["season", "week", "gsis_id"]))
    pg = (pg.join(games.select("game_id", "season", "week", "home_team", "away_team"), on="game_id", how="left")
          .join(roster, on=["season", "week", "gsis_id"], how="left"))
    def in_game(c):   # a team label only counts if that team actually played in this game
        return pl.when((pl.col(c) == pl.col("home_team")) | (pl.col(c) == pl.col("away_team"))).then(pl.col(c))
    pg = pg.with_columns(pl.coalesce(in_game("_t1"), in_game("_t2"), in_game("_t3"), in_game("_t4")).alias("team"))
    pg = pg.filter(pl.col("team").is_not_null()).select("game_id", "gsis_id", "team").unique(["game_id", "gsis_id"])
    pg = (pg.join(tgt.drop("team"), on=["game_id", "gsis_id"], how="left")
          .join(snaps.drop("team"), on=["game_id", "gsis_id"], how="left"))
    if routes is not None:
        pg = pg.join(routes.select("game_id", "gsis_id", "routes"), on=["game_id", "gsis_id"], how="left")
        tracked = routes.select("game_id", "team", "team_dropbacks_tracked").unique(["game_id", "team"])
        pg = pg.join(tracked, on=["game_id", "team"], how="left")
    else:
        pg = pg.with_columns(pl.lit(None, pl.Int64).alias("routes"), pl.lit(None, pl.Int64).alias("team_dropbacks_tracked"))
    ctx = tg.select("game_id", "team", "season", "week", "wi", "gameday", "gametime", "opponent",
                    pl.col("targets").alias("team_targets"), pl.col("dropbacks").alias("team_dropbacks"),
                    pl.col("plays").alias("team_plays"))
    pg = pg.join(ctx, on=["game_id", "team"], how="left")
    pg = attach_position(pg, pos, fallback)
    # Two-way / converted players (Travis Hunter CB->WR, Ben VanSumeren LB->FB): if a non-skill,
    # non-lineman player is targeted in this game (or a DB runs routes), keep the game and label it
    # with a FIXED mapping. (A "most common position across his career" rule was tried and failed
    # the leakage test: it looks at his future games, which shifted the position priors.)
    pg = pg.with_columns(
        pl.when(pl.col("position").is_in(SKILL)).then(pl.col("position"))
        .when(~pl.col("position").fill_null("").is_in(NEVER_RECEIVER)
              & ((pl.col("targets").fill_null(0) > 0)
                 | (pl.col("position").fill_null("").is_in(TWO_WAY) & (pl.col("routes").fill_null(0) > 0))))
        .then(pl.when(pl.col("position").fill_null("").is_in(TWO_WAY)).then(pl.lit("WR")).otherwise(pl.lit("RB")))
        .otherwise(pl.col("position")).alias("position")
    )
    pg = pg.filter(pl.col("position").is_in(SKILL))
    count_cols = ["targets", "receptions", "rec_yards", "air_yards", "xrec", "rz_targets", "ez_targets",
                  "deep_targets", "behind_los_targets", "third_down_targets", "neutral_targets"]
    pg = pg.with_columns([pl.col(c).fill_null(0) for c in count_cols])
    pg = pg.with_columns(
        pl.when(pl.col("team_dropbacks_tracked").is_not_null()).then(pl.col("routes").fill_null(0))
        .otherwise(None).alias("routes"),
        sdiv(pl.col("offense_snaps"), pl.col("offense_pct")).alias("team_offense_snaps"),
        pl.lit(True).alias("played"),
    )
    return pg


def attach_position(df, pos, fallback):
    p = pos.select("season", "week", "gsis_id", "position", "full_name").unique(["season", "week", "gsis_id"])
    df = (df.join(p, on=["season", "week", "gsis_id"], how="left").join(fallback, on="gsis_id", how="left")
          .with_columns(pl.coalesce("position", "pos_fallback").alias("position"),
                        pl.coalesce("full_name", "name_fallback").alias("player_name"))
          .drop("pos_fallback", "name_fallback", "full_name"))
    return df


def estimate_routes(pg, k=80.0):
    """Routes for games without participation data (2026+).
       routes_est = offense snaps x team dropback rate x route factor
    The route factor is the player's own routes-per-dropback-snap ratio from his previous
    two seasons, shrunk toward the position ratio with k pseudo-units (Bayesian shrinkage).
    Only earlier seasons are used, exactly as for 2026. Tested out of sample on 2023-25:
    mean error ~2.15 routes vs ~2.38 for the position ratio alone."""
    pg = pg.with_columns(sdiv(pl.col("offense_snaps") * pl.col("team_dropbacks"), pl.col("team_plays")).alias("_base"))
    have = pg.filter(pl.col("routes").is_not_null() & (pl.col("offense_snaps") > 0) & pl.col("_base").is_not_null())
    ps = have.group_by("gsis_id", "season").agg(pl.col("routes").sum().alias("_r"), pl.col("_base").sum().alias("_b"))
    pos_s = have.group_by("position", "season").agg(pl.col("routes").sum().alias("_pr"), pl.col("_base").sum().alias("_pb"))
    seasons = sorted(pg["season"].unique().to_list())
    pos_rows, ply_rows = [], []
    for s in seasons:
        prior = pos_s.filter(pl.col("season") < s) if s > FIRST_SEASON else pos_s.filter(pl.col("season") == s)
        pos_rows.append(prior.group_by("position").agg((pl.col("_pr").sum() / pl.col("_pb").sum()).alias("_fpos"))
                        .with_columns(pl.lit(s, pl.Int32).alias("season")))
        ply_rows.append(ps.filter(pl.col("season").is_between(s - 2, s - 1)).group_by("gsis_id")
                        .agg(pl.col("_r").sum(), pl.col("_b").sum()).with_columns(pl.lit(s, pl.Int32).alias("season")))
    pg = (pg.join(pl.concat(pos_rows), on=["season", "position"], how="left")
          .join(pl.concat(ply_rows), on=["season", "gsis_id"], how="left"))
    pg = pg.with_columns(((pl.col("_r").fill_null(0) + k * pl.col("_fpos")) / (pl.col("_b").fill_null(0) + k))
                         .alias("route_factor"))
    pg = pg.with_columns((pl.col("_base") * pl.col("route_factor")).clip(0, pl.col("team_dropbacks")).alias("routes_est"))
    pg = pg.with_columns(
        pl.coalesce("routes", "routes_est").alias("routes_best"),
        pl.when(pl.col("routes").is_not_null()).then(pl.lit("participation"))
        .when(pl.col("routes_est").is_not_null()).then(pl.lit("estimated")).otherwise(None).alias("routes_source"),
        pl.when(pl.col("routes").is_not_null()).then(pl.col("team_dropbacks_tracked"))
        .otherwise(pl.col("team_dropbacks")).alias("team_dropbacks_best"))
    # numerators and denominators must cover the same games
    pg = pg.with_columns(
        pl.when(pl.col("routes_best").is_not_null()).then(pl.col("team_dropbacks_best")).otherwise(None)
        .alias("team_dropbacks_best"),
        pl.when(pl.col("routes_best").is_not_null()).then(pl.col("targets")).otherwise(None).alias("targets_routed"))
    # out-of-sample accuracy where we can check it (most recent participation season)
    chk = pg.filter(pl.col("routes").is_not_null() & pl.col("routes_est").is_not_null() & (pl.col("routes") > 0))
    last = chk["season"].max()
    chk = chk.filter(pl.col("season") == last)
    if chk.height:
        err = (chk["routes_est"] - chk["routes"].cast(pl.Float64)).abs()
        cor = np.corrcoef(chk["routes_est"].to_numpy(), chk["routes"].to_numpy().astype(float))[0, 1]
        log(f"  route estimate check ({last}, out of sample, {chk.height:,} player-games): mean abs error "
            f"{err.mean():.2f} routes (actual mean {chk['routes'].mean():.1f}), corr {cor:.3f}")
    miss = pg.filter(pl.col("played") & pl.col("routes_best").is_null()).height
    log(f"  player-games with no routes at all (no participation and no snap record): {miss:,}")
    return pg.drop("_base", "_fpos", "_r", "_b", "route_factor")


def add_future_player_rows(pg, games, pos, fallback):
    """Rows for upcoming games, for players currently active on each roster."""
    last_played = games.filter(pl.col("played"))["gameday"].max()
    if last_played is None:
        return pg
    horizon = (datetime.strptime(last_played, "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
    fut = games.filter(~pl.col("played") & (pl.col("gameday") > last_played) & (pl.col("gameday") <= horizon))
    if fut.height == 0:
        return pg
    rows = []
    for side, opp in (("home_team", "away_team"), ("away_team", "home_team")):
        rows.append(fut.select("game_id", "season", "week", "wi", "gameday", "gametime",
                               pl.col(side).alias("team"), pl.col(opp).alias("opponent")))
    # only each team's NEXT game: a later game's features would be stale by kickoff
    fut_tg = pl.concat(rows).sort("gameday", "gametime").group_by("team", maintain_order=True).first()
    latest = (pos.filter(pl.col("position").is_in(SKILL))
              .join(fut_tg.select("season", "team", pl.col("week").alias("gweek")).unique(), on=["season", "team"])
              .filter(pl.col("week") <= pl.col("gweek"))
              .sort("week").unique(["season", "team", "gsis_id"], keep="last"))
    latest = latest.filter(pl.col("week") == pl.col("week").max().over("season", "team"))
    latest = latest.filter(pl.col("status") == "ACT")
    fr = fut_tg.join(latest.select("season", "team", "gsis_id", pl.col("position").alias("_sel_pos")),
                     on=["season", "team"], how="inner")
    fr = attach_position(fr, pos, fallback).with_columns(pl.col("_sel_pos").alias("position"),
                                                         pl.lit(False).alias("played")).drop("_sel_pos")
    log(f"  upcoming games: {fut.height} (through {horizon}); {fr.height:,} player rows")
    return pl.concat([pg, fr], how="diagonal_relaxed")


# ============================================================================ 3. decayed sums
def decayed(df, by, cols, h, suffix, inclusive=False):
    """Exponentially-decayed sums of past values, per group, by the week clock 'wi'.
         S_i = sum over earlier rows j of  x_j * 0.5 ** ((wi_i - wi_j) / h)
       inclusive=True also counts row i itself (used for 'state after this game').
       Computed with a cumulative-sum trick: S_i = r**e_i * cumsum(x_j * r**-e_j)."""
    r = 0.5 ** (1.0 / h)
    e = pl.col("wi") - pl.col("wi").min().over(by)
    exprs = []
    for c in cols:
        a = pl.col(c).cast(pl.Float64).fill_nan(0).fill_null(0) * (r ** (-e))
        cs = a.cum_sum().over(by)
        s = cs if inclusive else cs - a
        exprs.append((s * (r ** e)).alias(f"{c}__{suffix}"))
    return df.with_columns(exprs)


def add_draft_info(pg):
    """Draft round/pick and a draft tier. Undrafted = no draft record."""
    dp = pl.read_parquet(NFLV / "draft_picks" / "draft_picks.parquet").filter(pl.col("gsis_id").is_not_null())
    dp = dp.select("gsis_id", pl.col("season").cast(pl.Int32).alias("draft_year"), pl.col("round").alias("draft_round"),
                   pl.col("pick").alias("draft_pick")).unique("gsis_id", keep="first")
    pg = pg.join(dp, on="gsis_id", how="left")
    return pg.with_columns(
        pl.when(pl.col("draft_round") == 1).then(pl.lit("R1"))
        .when(pl.col("draft_round").is_between(2, 3)).then(pl.lit("R2-3"))
        .when(pl.col("draft_round").is_between(4, 7)).then(pl.lit("R4-7"))
        .otherwise(pl.lit("UDFA")).alias("draft_tier"),
        (pl.col("season") - pl.col("draft_year")).alias("years_since_draft"))


# ============================================================================ 4. Bayesian priors
def fit_beta_prior(succ, trials, min_trials):
    """Method-of-moments beta prior from player-season totals.
    Observed spread of rates = true spread between players + binomial noise;
    subtracting the noise leaves the true spread, which sets the prior strength.
    Returns (mean, kappa) where kappa = prior pseudo-trials (alpha + beta)."""
    m = trials >= min_trials
    s, n = succ[m], trials[m]
    if m.sum() < 20:
        return None
    p = s / n
    mu = s.sum() / n.sum()
    var_obs = np.average((p - mu) ** 2, weights=n)
    noise = mu * (1 - mu) * np.average(1 / n, weights=n)
    var_true = max(var_obs - noise, 1e-6)
    kappa = mu * (1 - mu) / var_true - 1
    return float(mu), float(np.clip(kappa, 2, 5000))


def fit_ratio_prior(obs, expected, min_exp):
    """Prior strength for an observed/expected ratio (catch rate over expected):
    how much the true ratio varies between players beyond Poisson-ish noise."""
    m = expected >= min_exp
    o, e = obs[m], expected[m]
    if m.sum() < 20:
        return None
    ratio = o / e
    mu = o.sum() / e.sum()
    var_obs = np.average((ratio - mu) ** 2, weights=e)
    noise = mu * np.average(1 / e, weights=e) * 0.35    # binomial noise ~ ratio*(1-cp)/xrec, cp~0.65
    var_true = max(var_obs - noise, 1e-6)
    return float(mu), float(np.clip(mu * 0.35 / var_true, 5, 5000))


def fit_normal_prior(sum_x, n, min_n):
    """Normal-normal prior for a mean (aDOT): returns (mean, k) where k = within/between variance."""
    m = n >= min_n
    if m.sum() < 20:
        return None
    means = sum_x[m] / n[m]
    mu = sum_x[m].sum() / n[m].sum()
    within = 110.0                                # variance of air yards per target (~10.5 yd SD)
    var_obs = np.average((means - mu) ** 2, weights=n[m])
    var_between = max(var_obs - within * np.average(1 / n[m], weights=n[m]), 1e-3)
    return float(mu), float(np.clip(within / var_between, 2, 2000))


PRIOR_SPECS = {
    # name: (kind, numerator, denominator, min denominator per player-season)
    "tshare": ("beta", "targets", "team_targets_played", 100),
    "tprr": ("beta", "targets_routed", "routes_best", 100),
    "rpart": ("beta", "routes_best", "team_dropbacks_best", 100),
    "snap": ("beta", "offense_snaps", "team_offense_snaps", 100),
    "catch_oe": ("ratio", "receptions", "xrec", 10),
    "adot": ("normal", "air_yards", "targets", 20),
    "xcatch": ("mean_only", "xrec", "targets", 1),
}


ENTRY_STATS = {"tshare": ("targets", "team_targets_played"), "tprr": ("targets_routed", "routes_best"),
               "rpart": ("routes_best", "team_dropbacks_best"), "snap": ("offense_snaps", "team_offense_snaps")}


def fit_entry_means(pg):
    """Hierarchical prior MEANS for usage rates: what genuine newcomers of this position and
    draft tier actually did in their first 4 career games, in earlier seasons only.
    (Fitting the prior on established players over-predicts debutants ~2.5x.)"""
    d = (pg.filter(pl.col("played")).sort("gsis_id", "wi")
         .with_columns(pl.int_range(pl.len()).over("gsis_id").alias("_k"),
                       pl.col("season").min().over("gsis_id").alias("_first_season"))
         .filter((pl.col("_k") < 4) & (pl.col("_first_season") > FIRST_SEASON)
                 & (pl.col("draft_year").is_null() | (pl.col("draft_year") >= FIRST_SEASON)))
         .with_columns(pl.when(pl.col("played")).then(pl.col("team_targets")).alias("team_targets_played")))
    rows = []
    for s in sorted(pg["season"].unique().to_list()):
        h = d.filter(pl.col("season") < s)
        for (position, tier), g in h.group_by("position", "draft_tier"):
            for name, (num, den) in ENTRY_STATS.items():
                n_den = g[den].sum()
                if g.height >= 30 and n_den and n_den > 0:
                    rows.append({"season": s, "position": position, "draft_tier": tier, "stat": name,
                                 "entry_mean": float(g[num].sum() / n_den), "entry_n": g.height})
    return pl.DataFrame(rows) if rows else None


def fit_priors(pg):
    """Priors for season s use only seasons before s (2016 uses itself: burn-in)."""
    played = pg.filter(pl.col("played"))
    ps = played.group_by("season", "gsis_id", "position").agg(
        pl.col("targets").sum(), pl.col("targets_routed").sum(), pl.col("team_targets").sum().alias("team_targets_played"),
        pl.col("routes_best").sum(), pl.col("team_dropbacks_best").sum(), pl.col("offense_snaps").sum(),
        pl.col("team_offense_snaps").sum(), pl.col("receptions").sum(), pl.col("xrec").sum(),
        pl.col("air_yards").sum())
    rows = []
    seasons = sorted(pg["season"].unique().to_list())
    for s in seasons:
        hist = ps.filter(pl.col("season") < s) if s > FIRST_SEASON else ps.filter(pl.col("season") == s)
        for position in SKILL:
            h = hist.filter(pl.col("position") == position)
            for name, (kind, num, den, mn) in PRIOR_SPECS.items():
                x, n = h[num].fill_null(0).to_numpy().astype(float), h[den].fill_null(0).to_numpy().astype(float)
                fit = {"beta": fit_beta_prior, "ratio": fit_ratio_prior, "normal": fit_normal_prior,
                       "mean_only": lambda a, b, m: (float(a.sum() / b.sum()), 0.0) if b.sum() > 0 else None}[kind](x, n, mn)
                if fit:
                    rows.append({"season": s, "position": position, "stat": name, "mean": fit[0], "strength": fit[1]})
    return pl.DataFrame(rows)


def player_features(pg, priors):
    """Pregame player rates: decayed counts + Bayesian prior -> posterior mean (and SD)."""
    pg = pg.sort("gsis_id", "wi", "gameday", "gametime")
    pg = pg.with_columns(
        pl.when(pl.col("played")).then(pl.col("team_targets")).otherwise(None).alias("team_targets_played"),
        pl.when(pl.col("played")).then(1).otherwise(0).alias("game_played_flag"),
    )
    base = ["targets", "targets_routed", "team_targets_played", "routes_best", "team_dropbacks_best", "offense_snaps",
            "team_offense_snaps", "receptions", "xrec", "air_yards", "rec_yards", "rz_targets", "deep_targets",
            "game_played_flag"]
    pw = priors.pivot(on="stat", index=["season", "position"], values=["mean", "strength"])
    pg = pg.join(pw, on=["season", "position"], how="left")
    entry = fit_entry_means(pg)
    if entry is not None:
        ew = entry.pivot(on="stat", index=["season", "position", "draft_tier"], values="entry_mean")
        ew = ew.rename({c: f"entry_{c}" for c in ENTRY_STATS if c in ew.columns})
        pg = pg.join(ew, on=["season", "position", "draft_tier"], how="left")
        # hierarchical prior mean: newcomer-type mean for players with little career, fading to
        # the established-player mean as games accumulate:  w = c / (c + career games before this one)
        pg = pg.sort("gsis_id", "wi", "gameday", "gametime").with_columns(
            (pl.col("played").cast(pl.Int32).cum_sum().over("gsis_id") - pl.col("played").cast(pl.Int32)).alias("_career"))
        w = ENTRY_FADE_GAMES / (ENTRY_FADE_GAMES + pl.col("_career"))
        for c in ENTRY_STATS:
            if f"entry_{c}" in pg.columns:
                pg = pg.with_columns(pl.when(pl.col(f"entry_{c}").is_not_null())
                                     .then(w * pl.col(f"entry_{c}") + (1 - w) * pl.col(f"mean_{c}"))
                                     .otherwise(pl.col(f"mean_{c}")).alias(f"mean_{c}")).drop(f"entry_{c}")
        pg = pg.drop("_career")
    # ROUTE DATA AS IT EXISTS AT THE TIME. Participation data (true routes) is published only
    # after a season ends, so during season s every route-based feature can use true routes for
    # earlier seasons but only ESTIMATED routes (estimate_routes) for season s's own games. The
    # weekly run is always in that position, so history is built the same way: route sums =
    # all-games sums with true routes - this season's part with true routes + this season's part
    # with estimated routes. (Using true in-season routes for past seasons made the backtest
    # look better than the weekly run can be: Phase 5 scored 0.017 worse in 2026 than the trend.)
    pg = pg.with_columns(
        pl.col("routes_est").alias("routes_e"),
        pl.when(pl.col("routes_est").is_not_null()).then(pl.col("team_dropbacks")).otherwise(None).alias("team_dropbacks_e"),
        pl.when(pl.col("routes_est").is_not_null()).then(pl.col("targets")).otherwise(None).alias("targets_routed_e"))
    ROUTE_TRUE = ["targets_routed", "routes_best", "team_dropbacks_best"]
    ROUTE_EST = ["targets_routed_e", "routes_e", "team_dropbacks_e"]
    feats = []
    for h in HALF_LIVES:
        sfx = f"h{h}"
        pg = decayed(pg, "gsis_id", base, h, sfx)
        pg = decayed(pg, ["gsis_id", "season"], ROUTE_TRUE + ROUTE_EST, h, f"{sfx}s")
        pg = pg.with_columns([(pl.col(f"{t}__{sfx}") - pl.col(f"{t}__{sfx}s") + pl.col(f"{e}__{sfx}s")).alias(f"{t}__{sfx}")
                              for t, e in zip(ROUTE_TRUE, ROUTE_EST)])
        pg = pg.drop([f"{c}__{sfx}s" for c in ROUTE_TRUE + ROUTE_EST])
        S = lambda c: pl.col(f"{c}__{sfx}")
        for name, num, den in (("tshare", "targets", "team_targets_played"), ("tprr", "targets_routed", "routes_best"),
                               ("rpart", "routes_best", "team_dropbacks_best"),
                               ("snap", "offense_snaps", "team_offense_snaps")):
            mu, k = pl.col(f"mean_{name}"), pl.col(f"strength_{name}")
            a = S(num) + k * mu
            b = S(den) - S(num) + k * (1 - mu)
            pg = pg.with_columns((a / (a + b)).alias(f"{name}_{sfx}"),
                                 ((a * b) / ((a + b) ** 2 * (a + b + 1))).sqrt().alias(f"{name}_sd_{sfx}"))
            feats += [f"{name}_{sfx}", f"{name}_sd_{sfx}"]
        mu, k = pl.col("mean_catch_oe"), pl.col("strength_catch_oe")
        pg = pg.with_columns(((S("receptions") + k * mu) / (S("xrec") + k)).alias(f"catch_oe_{sfx}"))
        pg = pg.with_columns(((S("xrec") + 20 * pl.col("mean_xcatch")) / (S("targets") + 20)).alias(f"xcatch_rate_{sfx}"))
        pg = pg.with_columns((pl.col(f"xcatch_rate_{sfx}") * pl.col(f"catch_oe_{sfx}")).clip(0.05, 0.99)
                             .alias(f"catch_rate_{sfx}"))
        feats += [f"xcatch_rate_{sfx}", f"catch_rate_{sfx}"]
        mu, k = pl.col("mean_adot"), pl.col("strength_adot")
        pg = pg.with_columns(((S("air_yards") + k * mu) / (S("targets") + k)).alias(f"adot_{sfx}"))
        g = S("game_played_flag")
        pg = pg.with_columns(
            sdiv(S("targets"), g).alias(f"targets_pg_{sfx}"), sdiv(S("receptions"), g).alias(f"receptions_pg_{sfx}"),
            sdiv(S("routes_best"), g).alias(f"routes_pg_{sfx}"),
            sdiv(S("rz_targets"), S("targets")).alias(f"rz_tshare_of_own_{sfx}"),
            sdiv(S("deep_targets"), S("targets")).alias(f"deep_rate_{sfx}"),
            sdiv(S("rec_yards"), S("receptions")).alias(f"yards_per_rec_{sfx}"),
            g.alias(f"eff_games_{sfx}"))
        feats += [f"catch_oe_{sfx}", f"adot_{sfx}", f"targets_pg_{sfx}", f"receptions_pg_{sfx}", f"routes_pg_{sfx}",
                  f"rz_tshare_of_own_{sfx}", f"deep_rate_{sfx}", f"yards_per_rec_{sfx}", f"eff_games_{sfx}"]
        pg = pg.drop([f"{c}__{sfx}" for c in base])
    # simple, transparent history features
    prev = lambda c: pl.col(c).shift(1).over("gsis_id")
    pg = pg.with_columns(
        prev("targets").alias("targets_last"), prev("receptions").alias("receptions_last"),
        pl.when(prev("season") == pl.col("season")).then(prev("routes_e")).otherwise(prev("routes_best")).alias("routes_last"),
        (pl.col("wi") - prev("wi")).alias("weeks_since_last_game"),
        (prev("team") != pl.col("team")).fill_null(False).alias("new_team"),
        (pl.col("game_played_flag").cum_sum().over("gsis_id") - pl.col("game_played_flag")).alias("career_games"),
    )
    pg = pg.with_columns(
        (pl.col("game_played_flag").cum_sum().over("gsis_id", "season") - pl.col("game_played_flag"))
        .alias("season_games"),
        (pl.col("targets").cum_sum().over("gsis_id", "season") - pl.col("targets")).alias("season_targets"),
    ).with_columns(sdiv(pl.col("season_targets"), pl.col("season_games")).alias("season_targets_pg"))
    # games with current team (resets on team change)
    pg = pg.with_columns((pl.col("team") != pl.col("team").shift(1).over("gsis_id")).fill_null(True)
                         .cum_sum().over("gsis_id").alias("_stint"))
    pg = pg.with_columns((pl.col("game_played_flag").cum_sum().over("gsis_id", "_stint")
                          - pl.col("game_played_flag")).alias("games_with_team")).drop("_stint")
    # share state AFTER each game (for the vacated-targets calculation)
    pg = decayed(pg, "gsis_id", ["targets", "team_targets_played"], 8, "post", inclusive=True)
    mu, k = pl.col("mean_tshare"), pl.col("strength_tshare")
    pg = pg.with_columns(((pl.col("targets__post") + k * mu) / (pl.col("team_targets_played__post") + k))
                         .alias("tshare_post_game")).drop("targets__post", "team_targets_played__post")
    pg = pg.drop([c for c in pg.columns if c.startswith(("mean_", "strength_"))] + ["routes_e", "team_dropbacks_e", "targets_routed_e"])
    return pg, feats + ["draft_round", "draft_pick", "years_since_draft"]


def vacated_targets(pg):
    """Target share of recent teammates who are NOT playing this game.
    Recent = played for this team in any of its previous 3 games. Their share is their
    Bayesian share after their last game. Historical rows use who actually played
    (known at inactives, ~90 min before kickoff); upcoming rows use the injury report."""
    team_games = pg.select("team", "game_id", "wi").unique().sort("team", "wi")
    team_games = team_games.with_columns(pl.int_range(pl.len()).over("team").alias("tg_idx"))
    p = pg.join(team_games.select("game_id", "team", "tg_idx"), on=["game_id", "team"], how="left")
    hist = p.filter(pl.col("played")).select("team", "gsis_id", "tg_idx", "tshare_post_game")
    # each (player, team-game) -> the next 3 team games he "should" be around for
    expand = hist.with_columns(pl.int_ranges(pl.col("tg_idx") + 1, pl.col("tg_idx") + 4).alias("next_idx")
                               ).explode("next_idx")
    expand = (expand.sort("tg_idx").unique(["team", "gsis_id", "next_idx"], keep="last")
              .select("team", "gsis_id", pl.col("next_idx").alias("tg_idx"), pl.col("tshare_post_game").alias("recent_share")))
    present = p.filter(pl.col("expected_active")).select("team", "gsis_id", "tg_idx").with_columns(pl.lit(True).alias("here"))
    absent = (expand.join(present, on=["team", "gsis_id", "tg_idx"], how="left")
              .filter(pl.col("here").is_null() & (pl.col("recent_share") > 0.02)))
    vac = absent.group_by("team", "tg_idx").agg(pl.col("recent_share").sum().alias("team_vacated_tshare"),
                                                pl.len().alias("team_n_absent_contributors"))
    p = p.join(vac, on=["team", "tg_idx"], how="left").with_columns(
        pl.col("team_vacated_tshare").fill_null(0.0), pl.col("team_n_absent_contributors").fill_null(0))
    # how much of the team's recent target share is active this game (incl. this player)
    act = (p.filter(pl.col("expected_active")).group_by("team", "tg_idx")
           .agg(pl.col("tshare_h8").sum().alias("team_active_tshare_sum"),
                (pl.col("position") == "WR").sum().alias("team_active_wr"),
                (pl.col("position") == "TE").sum().alias("team_active_te"),
                (pl.col("position") == "RB").sum().alias("team_active_rb")))
    p = p.join(act, on=["team", "tg_idx"], how="left").with_columns(
        sdiv(pl.col("tshare_h8"), pl.col("team_active_tshare_sum")).alias("tshare_h8_renorm"))
    return p.drop("tg_idx")


def injury_features(pg, seasons):
    inj = read_seasons("injuries", seasons)
    if inj is None:
        return pg.with_columns(pl.lit(None, pl.Utf8).alias("injury_status"))
    inj = (inj.with_columns(fix_team("team")).filter(pl.col("gsis_id").is_not_null())
           .select("season", "week", "team", "gsis_id", pl.col("report_status").alias("injury_status"),
                   pl.col("practice_status").alias("practice_status"))
           .unique(["season", "week", "gsis_id"], keep="last"))
    pg = pg.join(inj, on=["season", "week", "team", "gsis_id"], how="left")
    return pg.with_columns(
        (pl.col("injury_status") == "Questionable").fill_null(False).alias("inj_questionable"),
        (pl.col("injury_status") == "Doubtful").fill_null(False).alias("inj_doubtful"),
        pl.col("practice_status").str.contains("(?i)did not").fill_null(False).alias("practice_dnp"),
        pl.col("practice_status").str.contains("(?i)limited").fill_null(False).alias("practice_limited"),
    )


# ============================================================================ 5. team features
TEAM_BASE = ["plays", "dropbacks", "targets", "drives", "neutral_plays", "neutral_dropbacks", "neutral_xpass",
             "neutral_secs", "neutral_secs_n", "epa_sum", "receptions", "xrec", "air_yards",
             "targets_wr", "targets_te", "targets_rb", "game_flag"]


def team_rolling(tg):
    """Decayed team offense and defense rates (raw, not opponent-adjusted)."""
    tg = tg.sort("team", "wi").with_columns(pl.col("played").cast(pl.Int32).alias("game_flag"))
    allowed = [f"allowed_{c}" for c in TEAM_BASE if c != "game_flag"]
    feats = []
    for h in HALF_LIVES:
        sfx = f"h{h}"
        tg = decayed(tg, "team", TEAM_BASE + allowed, h, sfx)
        S = lambda c: pl.col(f"{c}__{sfx}")
        g = S("game_flag")
        k_neutral = 150.0     # shrink PROE toward 0 with ~150 neutral plays of pseudo-data
        new = {
            f"off_plays_pg_{sfx}": sdiv(S("plays"), g), f"off_dropbacks_pg_{sfx}": sdiv(S("dropbacks"), g),
            f"off_targets_pg_{sfx}": sdiv(S("targets"), g), f"off_drives_pg_{sfx}": sdiv(S("drives"), g),
            f"off_proe_{sfx}": (S("neutral_dropbacks") - S("neutral_xpass")) / (S("neutral_plays") + k_neutral),
            f"off_secs_per_play_{sfx}": (S("neutral_secs") + 30 * 28.0) / (S("neutral_secs_n") + 30),
            f"off_epa_pp_{sfx}": S("epa_sum") / (S("plays") + 100),
            f"off_catch_oe_{sfx}": (S("receptions") + 60) / (S("xrec") + 60),
            f"off_adot_{sfx}": (S("air_yards") + 30 * 7.8) / (S("targets") + 30),
            f"off_tshare_wr_{sfx}": sdiv(S("targets_wr"), S("targets")), f"off_tshare_te_{sfx}": sdiv(S("targets_te"), S("targets")),
            f"off_tshare_rb_{sfx}": sdiv(S("targets_rb"), S("targets")),
            f"def_plays_pg_{sfx}": sdiv(S("allowed_plays"), g), f"def_dropbacks_pg_{sfx}": sdiv(S("allowed_dropbacks"), g),
            f"def_targets_pg_{sfx}": sdiv(S("allowed_targets"), g),
            f"def_proe_{sfx}": (S("allowed_neutral_dropbacks") - S("allowed_neutral_xpass")) / (S("allowed_neutral_plays") + k_neutral),
            f"def_epa_pp_{sfx}": S("allowed_epa_sum") / (S("allowed_plays") + 100),
            f"def_catch_oe_{sfx}": (S("allowed_receptions") + 60) / (S("allowed_xrec") + 60),
            f"def_tshare_wr_{sfx}": sdiv(S("allowed_targets_wr"), S("allowed_targets")),
            f"def_tshare_te_{sfx}": sdiv(S("allowed_targets_te"), S("allowed_targets")),
            f"def_tshare_rb_{sfx}": sdiv(S("allowed_targets_rb"), S("allowed_targets")),
        }
        tg = tg.with_columns([v.alias(k) for k, v in new.items()])
        feats += list(new)
        tg = tg.drop([f"{c}__{sfx}" for c in TEAM_BASE + allowed])
    return tg, feats


# ---------------------------------------------------------------- rolling ridge (opponent adjustment)
RIDGE_METRICS = {
    # name: (y expression, observation weight expression)
    "plays": (pl.col("plays"), pl.lit(1.0)),
    "dropbacks": (pl.col("dropbacks"), pl.lit(1.0)),
    "targets": (pl.col("targets"), pl.lit(1.0)),
    "drives": (pl.col("drives"), pl.lit(1.0)),
    "proe": ((pl.col("neutral_dropbacks") - pl.col("neutral_xpass")) / pl.col("neutral_plays"),
             pl.col("neutral_plays") / 40),
    "secs_per_play": (pl.col("neutral_secs") / pl.col("neutral_secs_n"), pl.col("neutral_secs_n") / 30),
    "epa_pp": (pl.col("epa_sum") / pl.col("plays"), pl.col("plays") / 60),
    "catch_oe": ((pl.col("receptions") - pl.col("xrec")) / pl.col("targets"), pl.col("targets") / 35),
    "tshare_wr": (pl.col("targets_wr") / pl.col("targets"), pl.col("targets") / 35),
    "tshare_te": (pl.col("targets_te") / pl.col("targets"), pl.col("targets") / 35),
    "tshare_rb": (pl.col("targets_rb") / pl.col("targets"), pl.col("targets") / 35),
    "adot": (pl.col("air_yards") / pl.col("targets"), pl.col("targets") / 35),
}
RIDGE_GRID = {"half_life": [8, 16, 32], "lam": [1.0, 3.0, 10.0, 30.0]}


def ridge_design(df, teams):
    idx = {t: i for i, t in enumerate(teams)}
    n, T = df.height, len(teams)
    X = np.zeros((n, 2 * T + 1))
    o = np.array([idx[t] for t in df["team"].to_list()])
    d = np.array([idx[t] for t in df["opponent"].to_list()])
    X[np.arange(n), o] = 1.0
    X[np.arange(n), T + d] = 1.0
    X[:, 2 * T] = df["home_sign"].to_numpy().astype(float)
    return X


def ridge_fit(X, y, w, lam):
    """Weighted ridge with an unpenalised intercept (weighted mean) and home term."""
    mu = np.average(y, weights=w)
    W = w[:, None]
    A = X.T @ (X * W)
    pen = np.full(X.shape[1], lam)
    pen[-1] = 1e-3                       # home-field effect is barely penalised
    A[np.diag_indices_from(A)] += pen
    beta = np.linalg.solve(A, X.T @ (w * (y - mu)))
    return mu, beta


def rolling_ridge(tg, metric, half_life, lam, eval_seasons=None):
    """For every week, fit on all earlier team-games (time-decayed) and predict this
    week's games. Returns per team-game: offense effect, opponent defense effect,
    prediction. If eval_seasons is given, also returns weighted squared error there."""
    y_expr, w_expr = RIDGE_METRICS[metric]
    d = tg.select("game_id", "team", "opponent", "wi", "season", "home_sign", "played",
                  y_expr.alias("y"), w_expr.alias("w"))
    teams = sorted(set(d["team"].to_list()) | set(d["opponent"].to_list()))
    T = len(teams)
    train_all = d.filter(pl.col("played") & pl.col("y").is_not_null() & pl.col("y").is_finite() & (pl.col("w") > 0))
    tw = train_all["wi"].to_numpy()
    X_all = ridge_design(train_all, teams)
    y_all = train_all["y"].to_numpy().astype(float)
    w_all = train_all["w"].to_numpy().astype(float)
    out, se, sw = [], 0.0, 0.0
    idx = {t: i for i, t in enumerate(teams)}
    for wk in np.unique(d["wi"].to_numpy()):
        m = tw < wk
        if m.sum() < 64:
            continue
        ref = min(wk, tw[m].max() + 1)      # decay relative to the newest data available
        decay = 0.5 ** ((ref - tw[m]) / half_life)
        keep = decay > 1e-3
        ww = w_all[m][keep] * decay[keep]
        if keep.sum() < 64 or not np.isfinite(ww).all() or ww.sum() <= 0:
            continue                         # not enough usable history yet (guard)
        mu, beta = ridge_fit(X_all[m][keep], y_all[m][keep], ww, lam)
        rows = d.filter(pl.col("wi") == wk)
        o = np.array([beta[idx[t]] for t in rows["team"].to_list()])
        de = np.array([beta[T + idx[t]] for t in rows["opponent"].to_list()])
        pred = mu + o + de + beta[-1] * rows["home_sign"].to_numpy()
        out.append(rows.select("game_id", "team").with_columns(
            pl.Series(f"adj_{metric}_off", o), pl.Series(f"adj_{metric}_oppdef", de),
            pl.Series(f"adj_{metric}_pred", pred)))
        if eval_seasons is not None:
            ev = rows.with_columns(pl.Series("pred", pred)).filter(
                pl.col("season").cast(pl.Int64).is_in(eval_seasons) & pl.col("played") & pl.col("y").is_not_null()
                & pl.col("y").is_finite() & (pl.col("w") > 0))
            if ev.height:
                r = ev["y"].to_numpy() - ev["pred"].to_numpy()
                se += float((ev["w"].to_numpy() * r ** 2).sum())
                sw += float(ev["w"].to_numpy().sum())
    res = pl.concat(out) if out else None
    return res, (se / sw if sw else None)


def tune_and_fit_ridges(tg, skip_cv):
    params_path = OUT / "ridge_params.json"
    params = json.loads(params_path.read_text(encoding="utf-8")) if (skip_cv and params_path.exists()) else {}
    eval_seasons = [s for s in range(2017, 2024)]
    for metric in RIDGE_METRICS:
        if metric in params:
            continue
        t0 = time.time()
        best = None
        for hl in RIDGE_GRID["half_life"]:
            for lam in RIDGE_GRID["lam"]:
                _, mse = rolling_ridge(tg, metric, hl, lam, eval_seasons)
                if mse is not None and (best is None or mse < best[0]):
                    best = (mse, hl, lam)
        # baseline: predicting the league mean (to show how much the adjustment helps)
        _, base = rolling_ridge(tg, metric, 16, 1e9, eval_seasons)   # lambda huge = league mean only
        params[metric] = {"half_life": best[1], "lam": best[2], "cv_mse": best[0], "mean_only_mse": base}
        log(f"  ridge {metric:<13} half-life {best[1]:>2} wk, lambda {best[2]:>4}   CV MSE {best[0]:.5g} "
            f"vs {base:.5g} league-mean only ({1 - best[0] / base:+.1%} better)   ({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(params, indent=1), encoding="utf-8")
    feats = []
    for metric, p in params.items():
        res, _ = rolling_ridge(tg, metric, p["half_life"], p["lam"])
        tg = tg.join(res, on=["game_id", "team"], how="left")
        feats += [f"adj_{metric}_off", f"adj_{metric}_oppdef", f"adj_{metric}_pred"]
    return tg, feats


QB_OVERRIDES = HERE / "data" / "reference" / "qb_overrides.csv"


def projected_starters(tg):
    """The QB expected to start each team-game, using only what is known the day before:
         1. the depth chart as of the day before the game (2025+: ESPN daily charts, latest one
            dated before game day; earlier seasons: that week's published depth chart),
         2. skipping any QB listed Out or Doubtful on that week's final injury report,
         3. if the chart is missing or every QB on it is out: last game's starter.
       Then data/reference/qb_overrides.csv (season,week,team,qb_gsis_id) wins, for late news.
       The SAME rule is used for history and for upcoming games, so the backtest matches the
       weekly run. On 2025+ games it names the actual starter 97.8% of the time (90% of the
       games where the starter changed); 'last week's starter' gets those changes 0% right."""
    g = tg.select("game_id", "team", "season", "week", "gameday", "wi", "qb_actual").sort("team", "wi")
    g = g.with_columns(pl.col("qb_actual").shift(1).over("team").alias("_prev"))
    g = g.with_columns(pl.col("_prev").fill_null(strategy="forward").over("team").alias("last_qb"))
    weekly, daily = [], []
    for p in sorted((NFLV / "depth_charts").glob("depth_charts_*.parquet")):
        d = pl.read_parquet(p)
        if "dt" in d.columns:
            daily.append(d.filter(pl.col("pos_abb") == "QB").select(
                pl.col("dt"), pl.col("dt").str.slice(0, 10).alias("day"), "team", "gsis_id",
                pl.col("pos_rank").cast(pl.Int32).alias("rank")).drop_nulls("gsis_id"))
        elif "formation" in d.columns:
            weekly.append(norm_keys(d.filter((pl.col("position") == "QB") & (pl.col("formation") == "Offense")).select(
                "season", "week", pl.col("club_code").alias("team"), "gsis_id",
                pl.col("depth_team").cast(pl.Int32, strict=False).alias("rank"))).drop_nulls(["gsis_id", "week"]))
    charts = []
    if weekly:
        w = (pl.concat(weekly).sort("rank").group_by("season", "week", "team")
             .agg(pl.col("gsis_id").unique(maintain_order=True).alias("dq")))
        charts.append(g.join(w, on=["season", "week", "team"], how="inner").select("game_id", "team", "dq"))
    if daily:
        dd = pl.concat(daily)
        if CUTOFF is not None:
            dd = dd.filter(pl.col("day") < CUTOFF)
        snaps = dd.sort("rank").group_by("team", "dt", "day").agg(pl.col("gsis_id").unique(maintain_order=True).alias("dq"))
        j = (g.select("game_id", "team", "gameday").join(snaps, on="team", how="inner")
             .filter(pl.col("day") < pl.col("gameday")).sort("dt")
             .group_by("game_id", "team").agg(pl.col("dq").last()))
        charts.append(j)
    if charts:
        ch = pl.concat(charts, how="diagonal_relaxed").unique(["game_id", "team"], keep="last")
        g = g.join(ch, on=["game_id", "team"], how="left")
    else:
        g = g.with_columns(pl.lit(None, pl.List(pl.Utf8)).alias("dq"))
    inj = read_seasons("injuries", sorted(g["season"].unique().to_list()))
    if inj is not None:
        outs = (inj.filter(pl.col("report_status").is_in(["Out", "Doubtful"]))
                .group_by("season", "week", "team").agg(pl.col("gsis_id").unique().alias("outq")))
        g = g.join(outs, on=["season", "week", "team"], how="left")
    else:
        g = g.with_columns(pl.lit(None, pl.List(pl.Utf8)).alias("outq"))
    proj = []
    for r in g.select("dq", "outq", "last_qb").iter_rows():
        dq, outq, last = r[0] or [], set(r[1] or []), r[2]
        q = next((x for x in dq if x not in outq), None)
        proj.append(q if q is not None else last)
    g = g.with_columns(pl.Series("qb_id", proj, dtype=pl.Utf8))
    if QB_OVERRIDES.exists():
        ov = pl.read_csv(QB_OVERRIDES, infer_schema_length=0).filter(pl.col("qb_gsis_id").is_not_null())
        if ov.height:
            ov = ov.select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team",
                           pl.col("qb_gsis_id").alias("_ov"))
            g = g.join(ov, on=["season", "week", "team"], how="left").with_columns(
                pl.coalesce("_ov", "qb_id").alias("qb_id")).drop("_ov")
    else:
        QB_OVERRIDES.parent.mkdir(parents=True, exist_ok=True)
        QB_OVERRIDES.write_text("season,week,team,qb_gsis_id,note\n", encoding="utf-8")
    played = g.filter(pl.col("qb_actual").is_not_null())
    if played.height:
        acc = (played["qb_id"] == played["qb_actual"]).mean()
        ch = played.filter(pl.col("last_qb").is_not_null() & (pl.col("qb_actual") != pl.col("last_qb")))
        log(f"  projected starting QB = actual starter in {acc:.1%} of played team-games "
            f"({(ch['qb_id'] == ch['qb_actual']).mean():.1%} of the {ch.height:,} where the starter changed)")
    return g.select("game_id", "team", "qb_id", "last_qb")


def qb_features(tg, sc):
    """The PROJECTED starting QB (see projected_starters: known the day before, same rule for
    history and upcoming games) and his decayed form from games before this one.
    qb_actual = who really took the first dropback (history only; used to build QB records,
    never as a pregame feature)."""
    tg = tg.rename({"qb_id": "qb_actual"}) if "qb_id" in tg.columns else tg.with_columns(pl.lit(None, pl.Utf8).alias("qb_actual"))
    proj = projected_starters(tg)
    tg = tg.join(proj, on=["game_id", "team"], how="left")
    # every QB's own record, from every game he dropped back in (starts and relief)
    db = sc.filter(pl.col("qb_dropback") == 1).with_columns(
        pl.coalesce("passer_player_id", "rusher_player_id").alias("qb"))
    qg = db.filter(pl.col("qb").is_not_null()).group_by("game_id", "qb").agg(
        pl.len().alias("q_db"), pl.col("epa").sum().alias("q_epa"),
        pl.col("cpoe").drop_nulls().sum().alias("q_cpoe_sum"), pl.col("cpoe").drop_nulls().count().alias("q_cpoe_n"),
        pl.col("sack").sum().alias("q_sacks"))
    gw = tg.select("game_id", "wi").unique("game_id")
    qg = qg.join(gw, on="game_id", how="inner").sort("qb", "wi")
    cols = ["q_db", "q_epa", "q_cpoe_sum", "q_cpoe_n", "q_sacks"]
    # state AFTER each of his games (inclusive), then carried forward to any later date
    st = decayed(qg.rename({"qb": "qb_id"}), "qb_id", cols, 16, "h16", inclusive=True)
    st = st.with_columns(pl.col("q_db").cum_sum().over("qb_id").alias("career_db"))
    st = st.select(["qb_id", pl.col("wi").cast(pl.Float64).alias("wi_q")] + [f"{c}__h16" for c in cols] + ["career_db"]).sort("wi_q")
    q = tg.select("game_id", "team", "wi", "qb_id").with_columns((pl.col("wi").cast(pl.Float64) - 1e-6).alias("_wi_before")).sort("_wi_before")
    q = q.join_asof(st, left_on="_wi_before", right_on="wi_q", by="qb_id", strategy="backward", check_sortedness=False)
    r = 0.5 ** (1.0 / 16)
    decay = (r ** (pl.col("wi") - pl.col("wi_q"))).fill_null(0.0)
    q = q.with_columns([(pl.col(f"{c}__h16").fill_null(0) * decay).alias(f"{c}__h16") for c in cols])
    S = lambda c: pl.col(f"{c}__h16")
    q = q.with_columns(
        ((S("q_epa") + 150 * 0.0) / (S("q_db") + 150)).alias("qb_epa_db"),
        (S("q_cpoe_sum") / (S("q_cpoe_n") + 100)).alias("qb_cpoe"),
        ((S("q_sacks") + 150 * 0.07) / (S("q_db") + 150)).alias("qb_sack_rate"),
        S("q_db").alias("qb_eff_dropbacks"),
        pl.col("career_db").fill_null(0).alias("qb_career_dropbacks"),
    )
    keep = ["qb_epa_db", "qb_cpoe", "qb_sack_rate", "qb_eff_dropbacks", "qb_career_dropbacks"]
    tg = tg.join(q.select(["game_id", "team"] + keep), on=["game_id", "team"], how="left")
    # changed = projected starter differs from last game's actual starter (known pregame)
    tg = tg.with_columns((pl.col("last_qb").is_not_null() & (pl.col("qb_id") != pl.col("last_qb")))
                         .fill_null(False).alias("qb_changed")).drop("last_qb")
    return tg, keep + ["qb_changed"]


# ============================================================================ 6. assemble
def market_features(pg):
    if not CLEAN_ODDS.exists():
        return pg
    c = pl.read_parquet(CLEAN_ODDS).filter(pl.col("snapshot") == "hist_morning").select(
        "game_id", "gsis_id", pl.col("line").alias("mkt_line"), pl.col("p_over_power").alias("mkt_p_over"),
        pl.col("n_books").alias("mkt_n_books"))
    return pg.join(c, on=["game_id", "gsis_id"], how="left")


DICTIONARY = [
    # (prefix or exact name, group, description, when known)
    ("game_id", "key", "nflverse game id", "pregame"), ("gsis_id", "key", "nflverse player id", "pregame"),
    ("team", "key", "player's team", "pregame"), ("opponent", "key", "opposing team", "pregame"),
    ("season", "key", "season", "pregame"), ("week", "key", "week", "pregame"),
    ("wi", "key", "global week clock used for decay", "pregame"),
    ("position", "player", "WR / TE / RB (FB counted as RB)", "pregame"),
    ("draft_", "player", "draft year / round / overall pick / tier (R1, R2-3, R4-7, UDFA)", "pregame"),
    ("years_since_draft", "player", "seasons since drafted", "pregame"),
    ("player_name", "player", "display name", "pregame"),
    ("targets", "OUTCOME", "targets in this game", "postgame - never use as a feature"),
    ("receptions", "OUTCOME", "receptions in this game (the betting target)", "postgame - never use as a feature"),
    ("routes", "OUTCOME", "routes run (participation)", "postgame"),
    ("routes_best", "OUTCOME", "routes run (participation, else estimate)", "postgame"),
    ("routes_est", "OUTCOME", "routes estimated from snaps", "postgame"),
    ("offense_snaps", "OUTCOME", "offensive snaps", "postgame"), ("offense_pct", "OUTCOME", "snap share", "postgame"),
    ("rec_yards", "OUTCOME", "receiving yards", "postgame"), ("air_yards", "OUTCOME", "air yards on targets", "postgame"),
    ("xrec", "OUTCOME", "expected receptions (sum of completion probability)", "postgame"),
    ("team_targets", "OUTCOME", "team targets", "postgame"), ("team_dropbacks", "OUTCOME", "team dropbacks", "postgame"),
    ("team_plays", "OUTCOME", "team offensive plays", "postgame"),
    ("played", "OUTCOME", "player appeared (false = upcoming game)", "inactives"),
    ("tshare_", "player-bayes", "target share: decayed targets / team targets, beta prior by position", "pregame"),
    ("tprr_", "player-bayes", "targets per route run, beta prior", "pregame"),
    ("rpart_", "player-bayes", "route participation: routes / team dropbacks, beta prior", "pregame"),
    ("snap_", "player-bayes", "snap share, beta prior", "pregame"),
    ("catch_oe_", "player-bayes", "catches / expected catches, shrunk to the position ratio", "pregame"),
    ("adot_", "player-bayes", "average depth of target, normal prior", "pregame"),
    ("xcatch_rate_", "player-bayes", "expected catch rate of his targets (completion probability), shrunk", "pregame"),
    ("catch_rate_", "player-bayes", "projected catch rate = expected catch rate x catch rate over expected", "pregame"),
    ("targets_pg_", "player-rolling", "decayed targets per game played", "pregame"),
    ("receptions_pg_", "player-rolling", "decayed receptions per game played", "pregame"),
    ("routes_pg_", "player-rolling", "decayed routes per game played", "pregame"),
    ("rz_tshare_of_own_", "player-rolling", "share of own targets in the red zone", "pregame"),
    ("deep_rate_", "player-rolling", "share of own targets 20+ air yards", "pregame"),
    ("yards_per_rec_", "player-rolling", "yards per reception", "pregame"),
    ("eff_games_", "player-rolling", "effective number of recent games (decay-weighted)", "pregame"),
    ("targets_last", "player-rolling", "targets last game", "pregame"),
    ("receptions_last", "player-rolling", "receptions last game", "pregame"),
    ("routes_last", "player-rolling", "routes last game", "pregame"),
    ("weeks_since_last_game", "player-rolling", "weeks since previous appearance", "pregame"),
    ("new_team", "player-rolling", "first game for a new team", "pregame"),
    ("career_games", "player-rolling", "games played before this one", "pregame"),
    ("season_games", "player-rolling", "games played this season before this one", "pregame"),
    ("season_targets", "player-rolling", "targets this season before this game", "pregame"),
    ("games_with_team", "player-rolling", "games with current team before this one", "pregame"),
    ("tshare_post_game", "internal", "share after this game (used for vacated targets)", "postgame"),
    ("expected_active", "availability", "expected to play: actual (history) / injury report (upcoming)", "inactives"),
    ("team_vacated_tshare", "availability", "target share of recent teammates not playing", "inactives"),
    ("team_n_absent_contributors", "availability", "number of recent contributors not playing", "inactives"),
    ("team_active_", "availability", "active players by position / summed shares", "inactives"),
    ("tshare_h8_renorm", "availability", "own share / sum of active players' shares", "inactives"),
    ("injury_status", "injury", "official game status (Out/Doubtful/Questionable)", "friday"),
    ("practice_status", "injury", "last practice participation", "friday"),
    ("inj_", "injury", "injury report flags", "friday"), ("practice_", "injury", "practice flags", "friday"),
    ("off_", "team-rolling", "own offense, decayed (h = half-life in weeks)", "pregame"),
    ("def_", "team-rolling", "OPPONENT defense allowed, decayed", "pregame"),
    ("adj_", "team-ridge", "opponent-adjusted (rolling ridge): _off own offense effect, _oppdef opponent defense effect, _pred predicted value", "pregame"),
    ("qb_id", "qb", "PROJECTED starting QB: depth chart the day before, skipping QBs ruled Out/Doubtful", "pregame"),
    ("qb_actual", "OUTCOME", "QB who actually took the first dropback (builds QB records only)", "postgame"),
    ("qb_", "qb", "projected starting QB's form (decayed, shrunk) and whether he differs from last game's starter", "pregame"),
    ("spread", "market", "team point spread (positive = favoured), CLOSING line", "close"),
    ("total_line", "market", "game total, CLOSING line", "close"),
    ("implied_", "market", "implied points from spread and total (closing)", "close"),
    ("mkt_", "market", "receptions prop consensus at 10 AM (2024+): line, fair P(over), books", "pregame (10 AM)"),
    ("is_home", "context", "home team", "pregame"), ("home_sign", "context", "+1 home, -1 away, 0 neutral", "pregame"),
    ("rest_days", "context", "days since last game", "pregame"), ("opp_rest_days", "context", "opponent rest", "pregame"),
    ("short_week", "context", "5 or fewer days rest", "pregame"), ("off_bye", "context", "13+ days rest", "pregame"),
    ("travel_km", "context", "distance from usual home stadium", "pregame"),
    ("tz_shift_hours", "context", "longitude-based time-zone shift", "pregame"),
    ("neutral", "context", "neutral site", "pregame"), ("div_game", "context", "division game", "pregame"),
    ("primetime", "context", "kickoff 7 PM ET or later", "pregame"),
    ("international", "context", "played outside the USA", "pregame"),
    ("indoor", "context", "dome or closed roof", "pregame (roof decision can be late)"),
    ("wx_", "weather", "forecast (2022+) else actual weather; wind mph, gust, precip in, snow, temp F", "pregame"),
    ("wind_effective", "weather", "wind, 0 if indoor", "pregame"), ("precip_effective", "weather", "precip, 0 if indoor", "pregame"),
]


def write_dictionary(cols):
    rows = []
    for c in cols:
        match = next((d for d in DICTIONARY if c == d[0] or (d[0].endswith("_") and c.startswith(d[0]))), None)
        rows.append({"column": c, "group": match[1] if match else "other",
                     "description": match[2] if match else "", "known": match[3] if match else ""})
    pl.DataFrame(rows).write_csv(OUT / "feature_dictionary.csv")
    return pl.DataFrame(rows)


# ============================================================================ 7. validation
def coverage_report(pf):
    log("\n== feature coverage (share non-null) by season, selected features ==")
    cols = ["tshare_h8", "tprr_h8", "rpart_h8", "catch_oe_h8", "adj_targets_pred", "adj_proe_oppdef", "qb_epa_db",
            "wx_wind_mph", "spread", "mkt_p_over", "injury_status"]
    cols = [c for c in cols if c in pf.columns]
    cov = pf.filter(pl.col("played")).group_by("season").agg(
        [(1 - pl.col(c).null_count() / pl.len()).round(2).alias(c) for c in cols]).sort("season")
    with pl.Config(tbl_width_chars=220, tbl_cols=-1, tbl_rows=-1):
        log(str(cov))


def sanity_baseline(pf):
    """Not the model - a check that the features carry signal. A one-line structural
    projection:  E[receptions] = predicted team targets x target share x catch rate."""
    log("\n== sanity baseline (structural projection, no fitting) ==")
    d = pf.filter(pl.col("played") & (pl.col("season") >= 2018) & (pl.col("career_games") >= 1))
    d = d.with_columns(
        (pl.col("adj_targets_pred") * pl.col("tshare_h8") * pl.col("catch_rate_h8")).alias("proj_rec"),
        pl.col("receptions_pg_h3").alias("naive_recent"),
    ).filter(pl.col("proj_rec").is_not_null() & pl.col("naive_recent").is_not_null())
    for name, col in (("structural projection", "proj_rec"), ("recent average (3-wk half-life)", "naive_recent")):
        e = (d[col] - d["receptions"]).abs().mean()
        r = np.corrcoef(d[col].to_numpy(), d["receptions"].to_numpy())[0, 1]
        log(f"  {name:<34} MAE {e:.3f}   corr {r:.3f}   (n={d.height:,}, 2018+)")
    m = d.filter(pl.col("mkt_line").is_not_null() & (pl.col("receptions") != pl.col("mkt_line")))
    if m.height:
        lam = m["proj_rec"].to_numpy()
        line = m["mkt_line"].to_numpy()
        # Poisson P(X > line) - deliberately crude
        p_over = np.array([1 - sum(math.exp(-l) * l ** k / math.factorial(k) for k in range(int(np.floor(x)) + 1))
                           for l, x in zip(lam, line)])
        hit = (m["receptions"].to_numpy() > line).astype(float)
        mk = m["mkt_p_over"].to_numpy()
        ok = ~np.isnan(mk)
        brier = lambda p: float(np.mean((p[ok] - hit[ok]) ** 2))
        log(f"  vs market on {ok.sum():,} props (2024+): Brier  crude-Poisson {brier(np.clip(p_over, .01, .99)):.4f}"
            f"   market {brier(mk):.4f}   (lower is better; the market should win at this stage)")
        log(f"  correlation of projection with market line: {np.corrcoef(lam[ok], line[ok])[0, 1]:.3f}")


def leakage_test(cutoff):
    """Rebuild with every input truncated at the cutoff and compare pregame features for
    games before the cutoff. Any difference means a feature used future information."""
    global CUTOFF
    log(f"\n== leakage test: rebuilding as if today were {cutoff} ==")
    full = pl.read_parquet(OUT / "player_games.parquet")
    CUTOFF = cutoff
    trunc, _ = build(skip_cv=True, write=False)
    CUTOFF = None
    dic = pl.read_csv(OUT / "feature_dictionary.csv")
    feat = [r["column"] for r in dic.iter_rows(named=True)
            if r["group"] not in ("OUTCOME", "key", "internal") and r["column"] in trunc.columns]
    keys = ["game_id", "gsis_id"]
    a = full.filter(pl.col("gameday") < cutoff).select(keys + feat)
    b = trunc.filter(pl.col("gameday") < cutoff).select(keys + feat)
    j = a.join(b, on=keys, how="inner", suffix="__t")
    log(f"  compared {j.height:,} player-games (full build {a.height:,}, truncated {b.height:,}), {len(feat)} features")
    bad, examples = [], []
    for c in feat:
        x, y = j[c], j[f"{c}__t"]
        if x.dtype in (pl.Float64, pl.Float32):
            diff = ((x - y).abs() > 1e-6 * (1 + x.abs())).fill_null(False) | (x.is_null() != y.is_null())
        else:
            diff = (x.cast(pl.Utf8) != y.cast(pl.Utf8)).fill_null(False) | (x.is_null() != y.is_null())
        n = int(diff.sum())
        if n:
            bad.append((c, n))
            ex = j.filter(diff).select(keys + [c, f"{c}__t"]).head(200)
            examples.append(ex.rename({c: "full", f"{c}__t": "truncated"})
                            .with_columns(pl.lit(c).alias("feature"),
                                          pl.col("full").cast(pl.Utf8), pl.col("truncated").cast(pl.Utf8)))
    if bad:
        pl.concat(examples).write_csv(OUT / f"leakage_diffs_{cutoff}.csv")
        log(f"  FAILED (examples written to leakage_diffs_{cutoff}.csv) - features that changed when the future was removed:")
        for c, n in sorted(bad, key=lambda x: -x[1]):
            log(f"     {c:<32} {n:,} rows")
    else:
        log("  PASSED - no pregame feature changed when future data was removed")
    nxt = trunc.filter(~pl.col("played"))
    log(f"  upcoming-game rows built at the cutoff: {nxt.height:,} across {nxt['game_id'].n_unique()} games")
    return not bad


# ============================================================================ main build
def build(skip_cv=False, write=True):
    t0 = time.time()
    log("== loading ==")
    games = load_games()
    if CUTOFF:
        games = games.with_columns(pl.when(pl.col("gameday") >= CUTOFF).then(False).otherwise(pl.col("played")).alias("played"))
    seasons = sorted(games["season"].unique().to_list())
    pos, fallback = player_positions(seasons)
    if CUTOFF:
        cs = games.filter(pl.col("gameday") >= CUTOFF).sort("gameday").row(0, named=True)
        pos = pos.filter((pl.col("season") < cs["season"]) | ((pl.col("season") == cs["season"]) & (pl.col("week") <= cs["week"])))
    ctx = team_game_context(games)
    pbp = load_pbp(seasons, games)
    log(f"  {games.height:,} games ({games.filter(pl.col('played')).height:,} played), {pbp.height:,} plays")

    log("\n== base tables ==")
    tg, sc = build_team_games(pbp, ctx)
    tg = add_target_positions(tg, sc, pos, fallback)
    pg = build_player_games(pbp, sc, tg, pos, fallback, seasons, games)
    pg = add_future_player_rows(pg, games, pos, fallback)
    pg = estimate_routes(pg)
    log(f"  team-games {tg.height:,}, player-games {pg.height:,}")

    log("\n== Bayesian player features ==")
    pg = add_draft_info(pg)
    priors = fit_priors(pg)
    show = priors.filter(pl.col("season") == priors["season"].max()).sort("stat", "position")
    for r in show.iter_rows(named=True):
        log(f"  prior {r['season']} {r['position']} {r['stat']:<9} mean {r['mean']:.3f}  strength {r['strength']:.0f}")
    pg, pfeats = player_features(pg, priors)
    pg = injury_features(pg, seasons)
    pg = pg.with_columns(pl.when(pl.col("played")).then(True)
                         .otherwise(~pl.col("injury_status").fill_null("").is_in(["Out", "Doubtful"]))
                         .alias("expected_active"))
    pg = vacated_targets(pg)

    log("\n== team features ==")
    tg, tfeats = team_rolling(tg)
    tg, qfeats = qb_features(tg, sc)
    tg, rfeats = tune_and_fit_ridges(tg, skip_cv)

    log("\n== assembling ==")
    team_cols = ["game_id", "team", "is_home", "home_sign", "spread", "total_line", "implied_team_total",
                 "implied_opp_total", "rest_days", "opp_rest_days", "short_week", "off_bye", "travel_km",
                 "tz_shift_hours", "neutral", "div_game", "primetime", "international", "indoor", "roof", "surface",
                 "wx_wind_mph", "wx_gust_mph", "wx_precip_in", "wx_snow_in", "wx_temp_f", "wx_source",
                 "wind_effective", "precip_effective", "game_type"]
    off_cols = [c for c in tfeats if c.startswith("off_")] + rfeats + qfeats
    def_cols = [c for c in tfeats if c.startswith("def_")]
    pf = (pg.join(tg.select(team_cols + off_cols), on=["game_id", "team"], how="left")
          .join(tg.select(["game_id", "team"] + def_cols).rename({"team": "opponent"}), on=["game_id", "opponent"],
                how="left"))
    # position-matched opponent tendency (e.g. TE gets the opponent's TE-target tendency)
    pf = pf.with_columns(
        pl.when(pl.col("position") == "WR").then(pl.col("adj_tshare_wr_oppdef"))
        .when(pl.col("position") == "TE").then(pl.col("adj_tshare_te_oppdef"))
        .otherwise(pl.col("adj_tshare_rb_oppdef")).alias("adj_pos_tshare_oppdef"),
        pl.when(pl.col("position") == "WR").then(pl.col("adj_tshare_wr_pred"))
        .when(pl.col("position") == "TE").then(pl.col("adj_tshare_te_pred"))
        .otherwise(pl.col("adj_tshare_rb_pred")).alias("adj_pos_tshare_pred"))
    pf = market_features(pf)
    pf = pf.sort("gameday", "gametime", "game_id", "team", "gsis_id")
    log(f"  player_games: {pf.height:,} rows x {pf.width} columns   ({time.time() - t0:.0f}s)")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        games.write_parquet(OUT / "games.parquet", compression="zstd")
        tg.write_parquet(OUT / "team_games.parquet", compression="zstd")
        pf.write_parquet(OUT / "player_games.parquet", compression="zstd")
        priors.write_csv(OUT / "priors.csv")
        write_dictionary(pf.columns + [c for c in tg.columns if c not in pf.columns])
    return pf, tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leakage-test", metavar="YYYY-MM-DD", help="rebuild as of this date and compare")
    ap.add_argument("--skip-cv", action="store_true", help="reuse ridge settings from ridge_params.json")
    args = ap.parse_args()
    if args.leakage_test:
        if not (OUT / "player_games.parquet").exists():
            build(skip_cv=args.skip_cv)
        ok = leakage_test(args.leakage_test)
    else:
        pf, tg = build(skip_cv=args.skip_cv)
        coverage_report(pf)
        sanity_baseline(pf)
        ok = True
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation_report.txt").write_text("\n".join(LOG), encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
