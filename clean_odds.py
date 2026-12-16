# =============================================================================
#  NFL RECEPTIONS MODEL - CLEAN THE ODDS
#
#  WHAT IT DOES (in order)
#    1. Loads every receptions-prop price you have:
#         - the historical pull   odds_data/nfl_receptions_odds.csv   (one 10 AM snapshot/game)
#         - the live collector    odds_data/live/raw_props/*.json     (many snapshots/game)
#       and puts both into ONE common layout.
#    2. Matches each Odds API game to its nflverse game_id.
#    3. Matches each player NAME the books use to an nflverse player ID (gsis_id).
#    4. Pairs every Over price with its Under price (same game, book, player, line)
#       and removes the bookmaker's margin ("vig") to get fair probabilities.
#    5. Attaches what actually happened (did he play, how many catches) and grades
#       every line: over / under / push / void.
#    6. Builds a one-row-per-player-game "consensus" market table.
#    7. Prints data-quality checks and writes audit files you can inspect.
#
#  RUN (from the project folder)
#    .venv\Scripts\python.exe clean_odds.py
#
#  OUTPUT (data/clean/odds/)
#    receptions_odds_long.parquet       one row per snapshot x book x player x line
#    receptions_odds_consensus.parquet  one row per snapshot x player-game (main market)
#    player_name_matches.csv            every odds name -> player ID decision, and how
#    unmatched_players.csv              names it could not match (fix via overrides file)
#  And creates, if missing: data/reference/odds_player_overrides.csv  (your manual fixes)
#
#  Needs nfl_data_ingest.py to have been run first (it reads data/raw/nflverse/...).
# =============================================================================

import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import timezone

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
HIST_CSV = HERE / "odds_data" / "nfl_receptions_odds.csv"
LIVE_RAW = HERE / "odds_data" / "live" / "raw_props"
OUT = HERE / "data" / "clean" / "odds"
OVERRIDES = HERE / "data" / "reference" / "odds_player_overrides.csv"
ET = ZoneInfo("America/New_York")
UTC = timezone.utc

# Positions that catch passes. Used to break ties when two players in the same
# game share a name (e.g. DeVonta Smith WR vs Devonta Smith DB).
SKILL = ["WR", "TE", "RB", "FB", "QB"]

# The Odds API uses full team names; nflverse uses abbreviations.
TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}

# Names books use that no spelling rule can fix: whole-name aliases.
NAME_ALIASES = {
    "hollywoodbrown": "marquisebrown",
}
# First names that mean the same person (nickname <-> legal name).
NICKNAMES = [
    {"josh", "joshua"}, {"drew", "andrew"}, {"gabe", "gabriel"}, {"ken", "kenneth"},
    {"chig", "chigoziem"}, {"mike", "michael"}, {"matt", "matthew"}, {"chris", "christopher"},
    {"nick", "nicholas"}, {"tony", "anthony"}, {"rob", "robert", "bobby"}, {"will", "william"},
    {"zach", "zachary", "zack"}, {"cam", "cameron"}, {"jon", "jonathan"}, {"dan", "daniel", "danny"},
    {"ben", "benjamin"}, {"joe", "joseph", "joey"}, {"sam", "samuel"}, {"alex", "alexander"},
    {"pat", "patrick"}, {"tom", "thomas", "tommy"}, {"jake", "jacob"}, {"nate", "nathaniel", "nathan"},
    {"tim", "timothy"}, {"jeff", "jeffery", "jeffrey"}, {"greg", "gregory"}, {"dave", "david"},
    {"jim", "james", "jimmy"}, {"bill", "william"}, {"steve", "steven", "stephen"},
]


# ============================================================================ step 1: load
def load_hist():
    """The historical pull: one snapshot per game (10 AM ET on game day, or 3h before)."""
    if not HIST_CSV.exists():
        print(f"  (no historical file at {HIST_CSV.relative_to(HERE)})")
        return None
    d = pl.read_csv(HIST_CSV, infer_schema_length=50000)
    return d.select(
        pl.lit("hist").alias("source"),
        pl.lit("hist_morning").alias("snapshot"),
        pl.col("snapshot_returned_utc").alias("snapshot_utc"),
        "event_id", "kickoff_et", "away_team", "home_team", "bookmaker", "book_last_update",
        pl.lit("player_receptions").alias("market"),
        "player", "side", "line", "price_american",
    )


def load_live():
    """The live collector's raw JSON: many snapshots per game (close, morning, ...)."""
    files = sorted(LIVE_RAW.glob("*.json")) if LIVE_RAW.exists() else []
    if not files:
        print("  (no live snapshots yet)")
        return None
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        meta = d.get("_meta", {})
        ko = pl.Series([d["commence_time"]]).str.to_datetime(time_zone="UTC")[0].astimezone(ET)
        for b in d.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    rows.append({
                        "source": "live", "snapshot": meta.get("tier"),
                        "snapshot_utc": meta.get("pulled_at"), "event_id": d["id"],
                        "kickoff_et": ko.strftime("%Y-%m-%d %H:%M"),
                        "away_team": d["away_team"], "home_team": d["home_team"],
                        "bookmaker": b["key"], "book_last_update": m.get("last_update") or b.get("last_update"),
                        "market": m["key"], "player": o.get("description"), "side": o.get("name"),
                        "line": o.get("point"), "price_american": o.get("price")})
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("line").cast(pl.Float64), pl.col("price_american").cast(pl.Int64))


# ============================================================================ step 2: games
def attach_games(odds):
    """Odds API event -> nflverse game_id, by (date in ET, home team, away team)."""
    sched = pl.read_parquet(NFLV / "schedules" / "schedules.parquet").select(
        "game_id", "season", "week", "game_type", "gameday", "gametime", "home_team", "away_team")
    unknown = set(odds["home_team"].unique()) | set(odds["away_team"].unique())
    unknown -= set(TEAM_ABBR)
    if unknown:
        sys.exit(f"Unknown team names in odds: {unknown}. Add them to TEAM_ABBR.")
    ev = (odds.select("event_id", "kickoff_et", "home_team", "away_team").unique("event_id")
          .with_columns(pl.col("home_team").replace_strict(TEAM_ABBR).alias("home"),
                        pl.col("away_team").replace_strict(TEAM_ABBR).alias("away"),
                        pl.col("kickoff_et").str.slice(0, 10).alias("gameday")))
    m = ev.join(sched, left_on=["gameday", "home", "away"], right_on=["gameday", "home_team", "away_team"],
                how="left")
    # Fallback: neutral-site games sometimes list home/away the other way round.
    miss = m.filter(pl.col("game_id").is_null()).select(ev.columns)
    if miss.height:
        swapped = miss.join(sched, left_on=["gameday", "away", "home"],
                            right_on=["gameday", "home_team", "away_team"], how="left")
        m = pl.concat([m.filter(pl.col("game_id").is_not_null()), swapped], how="diagonal_relaxed")
    n_miss = m.filter(pl.col("game_id").is_null()).height
    print(f"  games: {ev.height} events, {ev.height - n_miss} matched to nflverse game_id")
    return odds.join(m.select("event_id", "game_id", "season", "week", "game_type", "home", "away"),
                     on="event_id", how="left")


# ============================================================================ step 3: players
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def name_key(s):
    """Reduce a name to letters only, so 'D.J. Moore', 'DJ Moore' and 'Dj Moore Jr.'
    all become 'djmoore'. Accents are stripped (e.g. 'e-acute' -> 'e')."""
    if s is None:
        return None
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’`]", "", s).replace("-", " ")
    s = SUFFIX.sub(" ", s)
    return re.sub(r"[^a-z]", "", s)


def split_name(s):
    """(first, last) in letters-only form, suffixes removed."""
    if s is None:
        return None, None
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’`]", "", s).replace("-", " ")
    parts = [p for p in SUFFIX.sub(" ", s).split() if p]
    if len(parts) < 2:
        return (parts[0] if parts else None), None
    return parts[0], "".join(parts[1:])


def same_first_name(a, b):
    if not a or not b:
        return False
    if a == b:
        return True
    return any(a in g and b in g for g in NICKNAMES)


def load_rosters(seasons):
    rw = pl.concat([pl.read_parquet(p) for s in seasons
                    for p in [NFLV / "rosters_weekly" / f"rosters_weekly_{s}.parquet"] if p.exists()],
                   how="diagonal_relaxed")
    return rw.select("season", "week", "team", "gsis_id", "pfr_id", "full_name", "first_name",
                     "last_name", "football_name", "position").filter(pl.col("gsis_id").is_not_null())


def candidate_pool(rosters, season, week, teams):
    """Players on either team that week. If that week's roster isn't published yet
    (future games), use the latest week available for that season."""
    r = rosters.filter((pl.col("season") == season) & pl.col("team").is_in(teams))
    exact = r.filter(pl.col("week") == week)
    if exact.height:
        return exact.unique("gsis_id")
    latest = r.filter(pl.col("week") <= week)
    if latest.height == 0:
        latest = r
    return latest.sort("week").unique("gsis_id", keep="last")


def prefer_skill(cands):
    """Among several candidates keep pass-catching positions, if that narrows it down."""
    skill = [c for c in cands if c["position"] in SKILL]
    return skill if skill else cands


def match_one(name, pool, overrides):
    """Return (gsis_id or None, method, note). Tiers go from strictest to loosest;
    the first tier that gives exactly one answer wins."""
    if name in overrides:
        return overrides[name], "override", ""
    k = NAME_ALIASES.get(name_key(name), name_key(name))
    players = pool.to_dicts()
    for p in players:
        p["_keys"] = {name_key(p["full_name"]), name_key(f'{p["football_name"]} {p["last_name"]}'),
                      name_key(f'{p["first_name"]} {p["last_name"]}')}
    # tier 1: exact letters-only match on full / football / legal name
    hits = [p for p in players if k in p["_keys"]]
    if len(hits) > 1:
        hits = prefer_skill(hits)
    if len(hits) == 1:
        return hits[0]["gsis_id"], "exact", ""
    if len(hits) > 1:
        return None, "ambiguous", "; ".join(f'{h["full_name"]} {h["team"]} {h["position"]}' for h in hits)
    first, last = split_name(name)
    skill = [p for p in players if p["position"] in SKILL]
    # tier 2: same last name + same first name or nickname of it (Josh/Joshua)
    same_last = [p for p in skill if split_name(p["full_name"])[1] == last]
    t2 = [p for p in same_last
          if same_first_name(first, split_name(p["full_name"])[0])
          or same_first_name(first, name_key(p["football_name"]))]
    if len(t2) == 1:
        return t2[0]["gsis_id"], "nickname", t2[0]["full_name"]
    # tier 3: same last name + same first initial
    t3 = [p for p in same_last if first and split_name(p["full_name"])[0][:1] == first[:1]]
    if len(t3) == 1:
        return t3[0]["gsis_id"], "last+initial", t3[0]["full_name"]
    # tier 4: the only pass-catcher in this game with that last name (Drew/Andrew Ogletree)
    if len(same_last) == 1:
        return same_last[0]["gsis_id"], "last_name_only", same_last[0]["full_name"]
    # tier 5: fuzzy spelling match among pass-catchers, must be clearly the best
    scored = sorted(((difflib.SequenceMatcher(None, k, name_key(p["full_name"])).ratio(), p) for p in skill),
                    key=lambda x: -x[0])
    if scored and scored[0][0] >= 0.85 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.05):
        return scored[0][1]["gsis_id"], "fuzzy", f'{scored[0][1]["full_name"]} ({scored[0][0]:.2f})'
    return None, "unmatched", ""


def load_overrides():
    if not OVERRIDES.exists():
        OVERRIDES.parent.mkdir(parents=True, exist_ok=True)
        OVERRIDES.write_text("odds_name,gsis_id,note\n")
        return {}
    o = pl.read_csv(OVERRIDES, infer_schema_length=0)
    return {r["odds_name"]: r["gsis_id"] for r in o.iter_rows(named=True) if r["odds_name"] and r["gsis_id"]}


def attach_players(odds):
    seasons = sorted(odds["season"].drop_nulls().unique().to_list())
    rosters = load_rosters(seasons)
    overrides = load_overrides()
    pairs = odds.filter(pl.col("game_id").is_not_null()).select(
        "game_id", "season", "week", "home", "away", "player").unique()
    out = []
    pools = {}
    for r in pairs.sort("game_id").iter_rows(named=True):
        gk = r["game_id"]
        if gk not in pools:
            pools[gk] = candidate_pool(rosters, r["season"], r["week"], [r["home"], r["away"]])
        gid, method, note = match_one(r["player"], pools[gk], overrides)
        out.append({"game_id": gk, "player": r["player"], "gsis_id": gid, "match_method": method,
                    "match_note": note})
    matches = pl.DataFrame(out, schema={"game_id": pl.Utf8, "player": pl.Utf8, "gsis_id": pl.Utf8,
                                         "match_method": pl.Utf8, "match_note": pl.Utf8})
    # who is that player? (name, position, team in that game)
    info = rosters.sort("week").unique(["season", "gsis_id", "team"], keep="last")
    games = pairs.select("game_id", "season", "home", "away").unique("game_id")
    matches = (matches.join(games, on="game_id", how="left")
               .join(info.select("season", "gsis_id", "team", "full_name", "position", "pfr_id"),
                     on=["season", "gsis_id"], how="left")
               .filter(pl.col("team").is_null() | (pl.col("team") == pl.col("home")) | (pl.col("team") == pl.col("away")))
               .unique(["game_id", "player"], keep="first")
               .with_columns(pl.when(pl.col("team") == pl.col("home")).then(pl.col("away"))
                             .otherwise(pl.col("home")).alias("opponent"))
               .rename({"full_name": "nflverse_name", "team": "player_team"})
               .drop("home", "away", "season"))
    return odds.join(matches, on=["game_id", "player"], how="left"), matches


# ============================================================================ step 4: pair + de-vig
def to_prob(american):
    """American odds -> implied probability (includes the book's margin)."""
    return pl.when(american > 0).then(100 / (american + 100)).otherwise(-american / (-american + 100))


def to_decimal(american):
    return pl.when(american > 0).then(1 + american / 100).otherwise(1 + 100 / (-american))


def power_devig(p_over, p_under):
    """Power method: find k with p_over^k + p_under^k = 1. Removes more margin from
    long shots than favourites, which matches how books actually shade prices."""
    po, pu = np.asarray(p_over, float), np.asarray(p_under, float)
    lo, hi = np.full(po.shape, 0.5), np.full(po.shape, 3.0)
    for _ in range(60):          # bisection: halve the search range 60 times
        k = (lo + hi) / 2
        too_big = po ** k + pu ** k > 1
        lo = np.where(too_big, k, lo)
        hi = np.where(too_big, hi, k)
    return po ** ((lo + hi) / 2)


def pair_sides(odds):
    key = ["source", "snapshot", "snapshot_utc", "event_id", "game_id", "season", "week", "game_type",
           "kickoff_et", "bookmaker", "market", "player", "gsis_id", "nflverse_name", "position",
           "player_team", "opponent", "match_method", "line"]
    # if a book shows the same side twice, keep its most recently updated price
    o = odds.sort("book_last_update").unique(key + ["side"], keep="last")
    over = o.filter(pl.col("side") == "Over").select(key + [pl.col("price_american").alias("over_american"),
                                                            pl.col("book_last_update").alias("over_updated")])
    under = o.filter(pl.col("side") == "Under").select(key + [pl.col("price_american").alias("under_american"),
                                                              pl.col("book_last_update").alias("under_updated")])
    p = over.join(under, on=key, how="full", coalesce=True, nulls_equal=True)
    p = p.with_columns(
        to_prob(pl.col("over_american")).alias("over_implied"),
        to_prob(pl.col("under_american")).alias("under_implied"),
        to_decimal(pl.col("over_american")).alias("over_decimal"),
        to_decimal(pl.col("under_american")).alias("under_decimal"),
    ).with_columns(
        (pl.col("over_implied") + pl.col("under_implied")).alias("overround"),
    ).with_columns(
        (pl.col("over_implied") / pl.col("overround")).alias("p_over_mult"),
    )
    both = p["overround"].is_not_null().to_numpy()
    pw = np.full(p.height, np.nan)
    if both.any():
        pw[both] = power_devig(p["over_implied"].to_numpy()[both], p["under_implied"].to_numpy()[both])
    return p.with_columns(pl.Series("p_over_power", pw).fill_nan(None))


# ============================================================================ step 5: outcomes
def attach_outcomes(p):
    seasons = sorted(p["season"].drop_nulls().unique().to_list())
    ps = pl.concat([pl.read_parquet(f) for s in seasons
                    for f in [NFLV / "player_stats_week" / f"player_stats_week_{s}.parquet"] if f.exists()],
                   how="diagonal_relaxed").select("game_id", pl.col("player_id").alias("gsis_id"),
                                                  "receptions", "targets")
    sc = pl.concat([pl.read_parquet(f) for s in seasons
                    for f in [NFLV / "snap_counts" / f"snap_counts_{s}.parquet"] if f.exists()],
                   how="diagonal_relaxed").select("game_id", pl.col("pfr_player_id").alias("pfr_id"),
                                                  "offense_snaps", "offense_pct")
    rosters = load_rosters(seasons).select("gsis_id", "pfr_id").drop_nulls().unique("gsis_id")
    played_games = set(ps["game_id"].unique().to_list())
    out = (p.join(ps, on=["game_id", "gsis_id"], how="left")
           .join(rosters, on="gsis_id", how="left")
           .join(sc, on=["game_id", "pfr_id"], how="left"))
    out = out.with_columns(
        pl.col("game_id").is_in(list(played_games)).alias("game_played"),
    ).with_columns(
        # he played if he shows up in the box score or logged an offensive snap
        pl.when(~pl.col("game_played")).then(None)
        .otherwise(pl.col("receptions").is_not_null() | (pl.col("offense_snaps").fill_null(0) > 0))
        .alias("player_played"),
    ).with_columns(
        pl.when(pl.col("player_played")).then(pl.col("receptions").fill_null(0)).otherwise(None)
        .alias("receptions"),
    ).with_columns(
        pl.when(pl.col("player_played").is_null()).then(pl.lit("pending"))
        .when(~pl.col("player_played")).then(pl.lit("void"))
        .when(pl.col("receptions") > pl.col("line")).then(pl.lit("over"))
        .when(pl.col("receptions") < pl.col("line")).then(pl.lit("under"))
        .otherwise(pl.lit("push")).alias("result"),
    )
    return out.drop("game_played")


# ============================================================================ step 6: consensus
def consensus(p):
    """One row per snapshot x player-game, from the main market only:
    the line most books offer, the average fair probability there, and the best prices."""
    main = p.filter((pl.col("market") == "player_receptions") & pl.col("gsis_id").is_not_null()
                    & pl.col("overround").is_not_null())
    snap = ["source", "snapshot", "game_id", "gsis_id"]
    by_line = main.group_by(snap + ["line"]).agg(
        pl.len().alias("n_books"),
        pl.col("p_over_mult").mean().alias("p_over_mult"),
        pl.col("p_over_power").mean().alias("p_over_power"),
        pl.col("p_over_power").std().alias("p_over_power_sd"),
        pl.col("overround").mean().alias("avg_overround"),
        pl.col("over_decimal").max().alias("best_over_decimal"),
        pl.col("under_decimal").max().alias("best_under_decimal"),
        pl.col("bookmaker").sort_by("over_decimal").last().alias("best_over_book"),
        pl.col("bookmaker").sort_by("under_decimal").last().alias("best_under_book"),
        pl.col("snapshot_utc").max().alias("snapshot_utc"),
    )
    # main line = offered by the most books; ties -> the one priced closest to 50/50
    main_line = (by_line.with_columns((pl.col("p_over_power") - 0.5).abs().alias("_dist"))
                 .sort(snap + ["n_books", "_dist"], descending=[False] * len(snap) + [True, False])
                 .unique(snap, keep="first").drop("_dist"))
    n_lines = main.group_by(snap).agg(pl.n_unique("line").alias("n_distinct_lines"),
                                      pl.n_unique("bookmaker").alias("n_books_any_line"))
    ctx = main.select(snap + ["season", "week", "game_type", "kickoff_et", "player", "nflverse_name",
                              "position", "player_team", "opponent", "player_played", "receptions"]
                      ).unique(snap)
    c = main_line.join(n_lines, on=snap, how="left").join(ctx, on=snap, how="left")
    return c.with_columns(
        pl.when(pl.col("player_played").is_null()).then(pl.lit("pending"))
        .when(~pl.col("player_played")).then(pl.lit("void"))
        .when(pl.col("receptions") > pl.col("line")).then(pl.lit("over"))
        .when(pl.col("receptions") < pl.col("line")).then(pl.lit("under"))
        .otherwise(pl.lit("push")).alias("result"))


# ============================================================================ step 7: checks
def checks(raw, p, c, matches):
    print("\n== data-quality checks ==")
    print(f"  raw price rows: {raw.height:,}  ->  paired lines: {p.height:,}")
    one = p.filter(pl.col("overround").is_null())
    print(f"  lines with only one side priced: {one.height:,} ({one.height / max(p.height, 1):.1%})"
          f"  [kept, but no fair probability]")
    mm = matches["match_method"].value_counts().sort("count", descending=True)
    print("  player-name matching (player-games):")
    for r in mm.iter_rows(named=True):
        print(f"     {r['match_method']:<15} {r['count']:>6,}")
    ov = p.filter(pl.col("overround").is_not_null()).group_by("bookmaker").agg(
        pl.len().alias("lines"), pl.col("overround").median().alias("median_margin"))
    print("  bookmaker margin (over + under implied, 1.00 = no margin):")
    for r in ov.sort("lines", descending=True).iter_rows(named=True):
        print(f"     {r['bookmaker']:<16} {r['lines']:>7,} lines   median {r['median_margin']:.3f}")
    odd = p.filter((pl.col("overround") < 1.0) | (pl.col("overround") > 1.25))
    print(f"  suspicious pairs (margin < 1.00 or > 1.25): {odd.height:,}")
    g = c.filter(pl.col("source") == "hist")
    if g.height:
        res = g["result"].value_counts().sort("count", descending=True)
        print("  consensus (historical) results:", ", ".join(f"{r['result']} {r['count']:,}" for r in res.iter_rows(named=True)))
        graded = g.filter(pl.col("result").is_in(["over", "under"]))
        if graded.height:
            # calibration sanity check: market fair prob vs how often the over hit
            cal = (graded.with_columns((pl.col("p_over_power") * 10).floor().clip(0, 9).alias("bin"),
                                       (pl.col("result") == "over").cast(pl.Float64).alias("hit"))
                   .group_by("bin").agg(pl.len().alias("n"), pl.col("p_over_power").mean().alias("market"),
                                        pl.col("hit").mean().alias("actual")).sort("bin"))
            print("  market calibration (fair P(over) vs how often the over hit):")
            for r in cal.filter(pl.col("n") >= 30).iter_rows(named=True):
                print(f"     market {r['market']:.2f}   actual {r['actual']:.2f}   (n={r['n']:,})")


# ============================================================================ main
def main():
    print("== loading odds ==")
    parts = [x for x in (load_hist(), load_live()) if x is not None]
    if not parts:
        sys.exit("No odds found.")
    raw = pl.concat(parts, how="diagonal_relaxed")
    print(f"  {raw.height:,} price rows "
          f"({', '.join(f'{k}: {v:,}' for k, v in raw.group_by('source').len().iter_rows())})")
    print("\n== matching games and players ==")
    odds = attach_games(raw)
    odds, matches = attach_players(odds)
    print("\n== pairing sides, removing the margin, grading results ==")
    p = attach_outcomes(pair_sides(odds))
    c = consensus(p)

    OUT.mkdir(parents=True, exist_ok=True)
    p.write_parquet(OUT / "receptions_odds_long.parquet", compression="zstd")
    c.write_parquet(OUT / "receptions_odds_consensus.parquet", compression="zstd")
    matches.sort(["match_method", "player"]).write_csv(OUT / "player_name_matches.csv")
    um = matches.filter(pl.col("gsis_id").is_null())
    um.group_by("player", "match_method").agg(pl.len().alias("games"), pl.col("game_id").first().alias("example_game"),
                                              pl.col("match_note").first()).sort("games", descending=True
                                              ).write_csv(OUT / "unmatched_players.csv")
    checks(raw, p, c, matches)
    print(f"\nSaved to {OUT.relative_to(HERE)}:")
    print(f"  receptions_odds_long.parquet       {p.height:,} rows")
    print(f"  receptions_odds_consensus.parquet  {c.height:,} rows")
    print(f"  player_name_matches.csv / unmatched_players.csv ({um.height} unmatched player-games)")
    if um.height:
        print(f"  -> add fixes to {OVERRIDES.relative_to(HERE)} (odds_name,gsis_id,note) and re-run")


if __name__ == "__main__":
    main()
