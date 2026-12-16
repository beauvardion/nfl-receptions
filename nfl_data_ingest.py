# =============================================================================
#  NFL RECEPTIONS MODEL - DATA INGEST (one script, every free source)
#
#  WHAT IT DOES
#    Downloads every free data source for the model into Parquet files under
#    data/raw/ , keeps a manifest of what it has, and on later runs only
#    re-downloads the current season (plus anything missing).
#
#  COMMANDS (run from the project folder, with the .venv Python)
#    .venv\Scripts\python.exe nfl_data_ingest.py            weekly update (default)
#    .venv\Scripts\python.exe nfl_data_ingest.py --full     re-download everything
#    .venv\Scripts\python.exe nfl_data_ingest.py --only nflverse,weather_actual
#                                                           run just some sources
#    .venv\Scripts\python.exe nfl_data_ingest.py --snapshot save "right now" data
#                                                           (injury reports, player status,
#                                                            projections, weather forecasts)
#                                                           - schedule daily
#    .venv\Scripts\python.exe nfl_data_ingest.py --list     list source names
#
#  FIRST RUN takes a while (play-by-play for 11 seasons, ~3,000 weather lookups,
#  ~3,000 ESPN game summaries). Later runs take a few minutes.
#
#  One-time install:
#    .venv\Scripts\python.exe -m pip install nflreadpy polars pyarrow requests tzdata
# =============================================================================

FIRST_SEASON = 2016          # earliest season for season-by-season tables
WEATHER_FORECAST_FIRST = "2022-01-01"   # archived forecasts start around here
POLITE_DELAY = 0.25          # seconds between calls to ESPN / Sleeper / Open-Meteo

# =============================================================================
#  Nothing below here needs to be changed
# =============================================================================

import argparse
import gzip
import io
import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import requests

try:
    import nflreadpy as nfl
except ImportError:
    raise SystemExit("nflreadpy is not installed. Run:  .venv\\Scripts\\python.exe -m pip install nflreadpy")

UTC = timezone.utc
ET = ZoneInfo("America/New_York")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
REF = DATA / "reference"
SNAP = DATA / "snapshots"
MANIFEST = DATA / "manifest.csv"
CATALOG = DATA / "catalog.csv"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "nfl-receptions-model/1.0 (personal research)"})


# ============================================================================ helpers
def now_utc():
    return datetime.now(UTC)


def stamp():
    return now_utc().strftime("%Y%m%dT%H%M%SZ")


def current_season():
    try:
        return int(nfl.get_current_season())
    except Exception:
        t = datetime.now(ET)
        return t.year if t.month >= 3 else t.year - 1


def _retry_io(fn, what):
    """OneDrive / antivirus can briefly lock files; retry instead of crashing."""
    for attempt in range(10):
        try:
            return fn()
        except PermissionError:
            time.sleep(1 + attempt)
    raise PermissionError(f"could not write {what} (locked by another program?)")


def write_parquet(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    def _w():
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(path)
    _retry_io(_w, path)
    return df.height


def write_gz_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    def _w():
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(obj, f)
        tmp.replace(path)
    _retry_io(_w, path)


def read_gz_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def http_get_json(url, params=None, tries=5, ok_404=False):
    """GET JSON with retries. Returns (json or None, status_code)."""
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=60)
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            try:
                return r.json(), 200
            except ValueError:
                return None, 200
        if r.status_code == 404 and ok_404:
            return None, 404
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        # 400s other than 429: return the body so the caller can log the reason
        return {"_error": r.text[:500]}, r.status_code
    return None, -1


def flatten(obj, prefix="", out=None, max_depth=6):
    """Flatten nested dicts into dotted keys. Lists of scalars -> joined string;
    lists of dicts are skipped (handled by callers when they matter)."""
    if out is None:
        out = {}
    if max_depth < 0:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("links", "$ref", "logos", "logo", "headshot", "flag"):
                continue
            flatten(v, f"{prefix}{k}.", out, max_depth - 1)
    elif isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            out[prefix[:-1]] = "|".join(str(x) for x in obj)
    else:
        out[prefix[:-1]] = obj
    return out


def rows_to_df(rows):
    """Build a DataFrame from dicts whose keys/types may vary row to row.
    Values are kept as strings when a column mixes types, so nothing is lost."""
    if not rows:
        return pl.DataFrame()
    keys = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    cols = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        types = {type(v) for v in vals if v is not None}
        if types <= {int} or types <= {float} or types <= {int, float}:
            cols[k] = pl.Series(k, [float(v) if v is not None else None for v in vals]
                                if float in types else vals)
        elif types <= {bool}:
            cols[k] = pl.Series(k, vals, dtype=pl.Boolean)
        else:
            cols[k] = pl.Series(k, [None if v is None else str(v) for v in vals], dtype=pl.Utf8)
    return pl.DataFrame(cols)


# ============================================================================ manifest
_manifest_rows = []


def record(source, part, status, rows=None, cols=None, path=None, note=""):
    _manifest_rows.append({
        "run_at_utc": now_utc().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source, "part": str(part), "status": status,
        "rows": rows, "cols": cols,
        "path": str(Path(path).relative_to(HERE)) if path else "",
        "note": str(note)[:300]})
    flag = {"ok": "  ok ", "skip": " skip", "empty": "empty", "error": "ERROR"}.get(status, status)
    extra = f"{rows:>9,} rows" if rows is not None else ""
    print(f"  [{flag}] {source:<24} {str(part):<14} {extra}  {note[:90] if status != 'ok' else ''}")


def save_manifest():
    if not _manifest_rows:
        return
    new = rows_to_df(_manifest_rows)
    if MANIFEST.exists():
        old = pl.read_csv(MANIFEST, infer_schema_length=0)
        new = pl.concat([old, new.cast(pl.Utf8)], how="diagonal_relaxed")
    else:
        new = new.cast(pl.Utf8)
    _retry_io(lambda: new.write_csv(MANIFEST), MANIFEST)


# ============================================================================ nflverse
def seasons_to_fetch(first, full, path_fn, cur):
    """Past seasons only if missing (or --full); the current season always."""
    out = []
    for s in range(max(first, FIRST_SEASON), cur + 1):
        if full or s == cur or not path_fn(s).exists():
            out.append(s)
    return out


NOT_PUBLISHED = ("404", "Not Found", "No data", "Season must be between", "must be between")
TRANSIENT = ("500", "502", "503", "504", "Server Error", "timed out", "Timeout", "Connection",
             "RemoteDisconnected", "IncompleteRead")


def with_retries(fn, tries=4):
    """nflreadpy doesn't retry; GitHub occasionally answers 500. Retry those."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if attempt < tries - 1 and any(t in msg for t in TRANSIENT):
                time.sleep(5 * (attempt + 1))
                continue
            raise


def _first_line(e):
    return str(e).splitlines()[0] if str(e) else type(e).__name__


def nflverse_by_season(name, loader, first, full, cur, **kwargs):
    folder = RAW / "nflverse" / name
    path_fn = lambda s: folder / f"{name}_{s}.parquet"
    for s in seasons_to_fetch(first, full, path_fn, cur):
        try:
            df = with_retries(lambda: loader(s, **kwargs))
            if df is None or df.height == 0:
                record(name, s, "empty", 0, note="no data published for this season yet")
                continue
            n = write_parquet(df, path_fn(s))
            record(name, s, "ok", n, df.width, path_fn(s))
        except Exception as e:
            msg = _first_line(e)
            # a missing season usually means "not published (yet)", not a bug
            status = "empty" if any(t in msg for t in NOT_PUBLISHED) else "error"
            record(name, s, status, note=msg)


def nflverse_whole(name, loader, **kwargs):
    path = RAW / "nflverse" / name / f"{name}.parquet"
    try:
        df = with_retries(lambda: loader(**kwargs))
        n = write_parquet(df, path)
        record(name, "all", "ok", n, df.width, path)
    except Exception as e:
        record(name, "all", "error", note=_first_line(e))


def src_nflverse(full, cur):
    print("\n== nflverse (season by season) ==")
    nflverse_by_season("pbp", lambda s: nfl.load_pbp(s), 2016, full, cur)
    nflverse_by_season("player_stats_week", lambda s: nfl.load_player_stats(s, summary_level="week"), 2016, full, cur)
    nflverse_by_season("team_stats_week", lambda s: nfl.load_team_stats(s, summary_level="week"), 2016, full, cur)
    nflverse_by_season("snap_counts", lambda s: nfl.load_snap_counts(s), 2016, full, cur)
    nflverse_by_season("participation", lambda s: nfl.load_participation(s), 2016, full, cur)
    nflverse_by_season("ftn_charting", lambda s: nfl.load_ftn_charting(s), 2022, full, cur)
    for st in ("receiving", "passing", "rushing"):
        nflverse_by_season(f"nextgen_{st}", lambda s, st=st: nfl.load_nextgen_stats(s, stat_type=st), 2016, full, cur)
    for st in ("rec", "pass", "rush", "def"):
        nflverse_by_season(f"pfr_adv_{st}_week", lambda s, st=st: nfl.load_pfr_advstats(s, stat_type=st, summary_level="week"),
                           2018, full, cur)
    nflverse_by_season("injuries", lambda s: nfl.load_injuries(s), 2016, full, cur)
    nflverse_by_season("depth_charts", lambda s: nfl.load_depth_charts(s), 2016, full, cur)
    nflverse_by_season("rosters", lambda s: nfl.load_rosters(s), 2016, full, cur)
    nflverse_by_season("rosters_weekly", lambda s: nfl.load_rosters_weekly(s), 2016, full, cur)
    nflverse_by_season("officials", lambda s: nfl.load_officials(s), 2016, full, cur)
    nflverse_by_season("ff_opportunity_weekly", lambda s: nfl.load_ff_opportunity(s, stat_type="weekly"), 2016, full, cur)
    nflverse_by_season("ff_opportunity_pbp_pass", lambda s: nfl.load_ff_opportunity(s, stat_type="pbp_pass"), 2016, full, cur)
    nflverse_by_season("ff_opportunity_pbp_rush", lambda s: nfl.load_ff_opportunity(s, stat_type="pbp_rush"), 2016, full, cur)

    print("\n== nflverse (whole tables) ==")
    nflverse_whole("schedules", nfl.load_schedules, seasons=True)
    nflverse_whole("players", nfl.load_players)
    nflverse_whole("teams", nfl.load_teams)
    nflverse_whole("ff_playerids", nfl.load_ff_playerids)
    nflverse_whole("trades", nfl.load_trades)
    nflverse_whole("contracts", nfl.load_contracts)
    nflverse_whole("combine", nfl.load_combine, seasons=True)
    nflverse_whole("draft_picks", nfl.load_draft_picks, seasons=True)
    for t in ("draft", "week", "all"):
        nflverse_whole(f"ff_rankings_{t}", nfl.load_ff_rankings, type=t)
    for st in ("rec", "pass", "rush", "def"):
        nflverse_whole(f"pfr_adv_{st}_season", nfl.load_pfr_advstats, seasons=True,
                       stat_type=st, summary_level="season")


# ============================================================================ ESPN archive (QBR, FPI)
ESPN_ARCHIVE_BASE = "https://github.com/nflverse/espnscrapeR-data/raw/master/data/"
ESPN_ARCHIVE_FILES = [
    "qbr-nfl-weekly.csv", "qbr-nfl-season.csv", "fpi-season.csv", "fpi-eff-season.csv",
    "espn-winrate.csv", "weekly-winrate-2021.csv", "weekly-winrate-2022.csv",
    "pbwr-weekly-2021.csv", "fpi-weekly-2020.csv", "fpi-weekly-2021.csv", "fpi-weekly-2022.csv",
    "fpi-eff-weekly-2021.csv", "fpi-eff-weekly-2022.csv", "proj-weekly-2021.csv", "proj-weekly-2022.csv",
]


def src_espn_archive(full, cur):
    print("\n== ESPN archive (QBR, FPI, win rates via nflverse/espnscrapeR-data) ==")
    for f in ESPN_ARCHIVE_FILES:
        name = f.replace(".csv", "").replace("-", "_")
        path = RAW / "espn_archive" / f"{name}.parquet"
        if path.exists() and not full:
            record("espn_archive", name, "skip", note="already saved (archive is not updated weekly)")
            continue
        try:
            r = SESSION.get(ESPN_ARCHIVE_BASE + f, timeout=120)
            if r.status_code == 404:
                record("espn_archive", name, "empty", note="file not in archive")
                continue
            r.raise_for_status()
            df = pl.read_csv(io.BytesIO(r.content), infer_schema_length=0)   # all text: clean later
            n = write_parquet(df, path)
            record("espn_archive", name, "ok", n, df.width, path)
        except Exception as e:
            record("espn_archive", name, "error", note=str(e))


# ============================================================================ venues
# (lat, lon, city, country, roof type). Coordinates are stadium centres; weather
# models work on 1-25 km grids so this precision is more than enough.
VENUES = {
    "ATL_GEORGIA_DOME": (33.7577, -84.4009, "Atlanta", "USA", "dome"),
    "ATL_MERCEDES_BENZ": (33.7554, -84.4008, "Atlanta", "USA", "retractable"),
    "BAL_MT_BANK": (39.2780, -76.6227, "Baltimore", "USA", "outdoor"),
    "NE_GILLETTE": (42.0909, -71.2643, "Foxborough", "USA", "outdoor"),
    "BUF_HIGHMARK": (42.7738, -78.7870, "Orchard Park", "USA", "outdoor"),
    "CAR_BANK_OF_AMERICA": (35.2258, -80.8528, "Charlotte", "USA", "outdoor"),
    "CHI_SOLDIER": (41.8623, -87.6167, "Chicago", "USA", "outdoor"),
    "CIN_PAYCOR": (39.0955, -84.5160, "Cincinnati", "USA", "outdoor"),
    "CLE_HUNTINGTON": (41.5061, -81.6995, "Cleveland", "USA", "outdoor"),
    "DAL_ATT": (32.7473, -97.0945, "Arlington", "USA", "retractable"),
    "DEN_MILE_HIGH": (39.7439, -105.0201, "Denver", "USA", "outdoor"),
    "DET_FORD": (42.3400, -83.0456, "Detroit", "USA", "dome"),
    "GB_LAMBEAU": (44.5013, -88.0622, "Green Bay", "USA", "outdoor"),
    "HOU_NRG": (29.6847, -95.4107, "Houston", "USA", "retractable"),
    "IND_LUCAS_OIL": (39.7601, -86.1639, "Indianapolis", "USA", "retractable"),
    "JAX_EVERBANK": (30.3239, -81.6373, "Jacksonville", "USA", "outdoor"),
    "KC_ARROWHEAD": (39.0489, -94.4839, "Kansas City", "USA", "outdoor"),
    "LA_SOFI": (33.9535, -118.3392, "Inglewood", "USA", "dome"),
    "LA_STUBHUB_CENTER": (33.8644, -118.2611, "Carson", "USA", "outdoor"),
    "LA_COLISEUM": (34.0141, -118.2879, "Los Angeles", "USA", "outdoor"),
    "LV_ALLEGIANT": (36.0909, -115.1833, "Las Vegas", "USA", "dome"),
    "MIA_HARD_ROCK": (25.9580, -80.2389, "Miami Gardens", "USA", "outdoor"),
    "MIN_US_BANK": (44.9737, -93.2577, "Minneapolis", "USA", "dome"),
    "TEN_NISSAN": (36.1665, -86.7713, "Nashville", "USA", "outdoor"),
    "NO_SUPERDOME": (29.9511, -90.0812, "New Orleans", "USA", "dome"),
    "NY_METLIFE": (40.8135, -74.0745, "East Rutherford", "USA", "outdoor"),
    "OAK_COLISEUM": (37.7516, -122.2005, "Oakland", "USA", "outdoor"),
    "PHI_LINCOLN": (39.9008, -75.1675, "Philadelphia", "USA", "outdoor"),
    "ARI_STATE_FARM": (33.5276, -112.2626, "Glendale", "USA", "retractable"),
    "PIT_ACRISURE": (40.4468, -80.0158, "Pittsburgh", "USA", "outdoor"),
    "SD_QUALCOMM": (32.7831, -117.1196, "San Diego", "USA", "outdoor"),
    "SEA_LUMEN": (47.5952, -122.3316, "Seattle", "USA", "outdoor"),
    "SF_LEVIS": (37.4030, -121.9700, "Santa Clara", "USA", "outdoor"),
    "TB_RAYMOND_JAMES": (27.9759, -82.5033, "Tampa", "USA", "outdoor"),
    "WAS_NORTHWEST": (38.9078, -76.8645, "Landover", "USA", "outdoor"),
    # international
    "LON_WEMBLEY": (51.5560, -0.2795, "London", "UK", "outdoor"),
    "LON_TWICKENHAM": (51.4560, -0.3415, "London", "UK", "outdoor"),
    "LON_TOTTENHAM": (51.6043, -0.0664, "London", "UK", "outdoor"),
    "MEX_AZTECA": (19.3029, -99.1505, "Mexico City", "Mexico", "outdoor"),
    "MUN_ALLIANZ": (48.2188, 11.6247, "Munich", "Germany", "outdoor"),
    "FRA_DEUTSCHE_BANK": (50.0686, 8.6455, "Frankfurt", "Germany", "outdoor"),
    "BER_OLYMPIASTADION": (52.5147, 13.2395, "Berlin", "Germany", "outdoor"),
    "SAO_CORINTHIANS": (-23.5453, -46.4742, "Sao Paulo", "Brazil", "outdoor"),
    "DUB_CROKE_PARK": (53.3607, -6.2512, "Dublin", "Ireland", "outdoor"),
    "MAD_BERNABEU": (40.4531, -3.6883, "Madrid", "Spain", "retractable"),
    "MEL_MCG": (-37.8200, 144.9834, "Melbourne", "Australia", "outdoor"),
    "RIO_MARACANA": (-22.9122, -43.2302, "Rio de Janeiro", "Brazil", "outdoor"),
    "PAR_STADE_DE_FRANCE": (48.9245, 2.3601, "Saint-Denis", "France", "outdoor"),
}

# schedule 'stadium' name -> venue (checked first: names are more reliable than ids)
NAME_TO_VENUE = {
    "Georgia Dome": "ATL_GEORGIA_DOME", "Mercedes-Benz Stadium": "ATL_MERCEDES_BENZ",
    "M&T Bank Stadium": "BAL_MT_BANK", "Gillette Stadium": "NE_GILLETTE",
    "New Era Field": "BUF_HIGHMARK", "Highmark Stadium": "BUF_HIGHMARK", "Bills Stadium": "BUF_HIGHMARK",
    "Bank of America Stadium": "CAR_BANK_OF_AMERICA", "Soldier Field": "CHI_SOLDIER",
    "Paul Brown Stadium": "CIN_PAYCOR", "Paycor Stadium": "CIN_PAYCOR",
    "FirstEnergy Stadium": "CLE_HUNTINGTON", "Cleveland Browns Stadium": "CLE_HUNTINGTON",
    "Huntington Bank Field": "CLE_HUNTINGTON", "AT&T Stadium": "DAL_ATT",
    "Empower Field at Mile High": "DEN_MILE_HIGH", "Sports Authority Field at Mile High": "DEN_MILE_HIGH",
    "Broncos Stadium at Mile High": "DEN_MILE_HIGH", "Ford Field": "DET_FORD",
    "Lambeau Field": "GB_LAMBEAU", "NRG Stadium": "HOU_NRG", "Reliant Stadium": "HOU_NRG",
    "Lucas Oil Stadium": "IND_LUCAS_OIL", "EverBank Field": "JAX_EVERBANK",
    "EverBank Stadium": "JAX_EVERBANK", "TIAA Bank Stadium": "JAX_EVERBANK", "TIAA Bank Field": "JAX_EVERBANK",
    "Arrowhead Stadium": "KC_ARROWHEAD", "GEHA Field at Arrowhead Stadium": "KC_ARROWHEAD",
    "SoFi Stadium": "LA_SOFI", "StubHub Center": "LA_STUBHUB_CENTER", "Dignity Health Sports Park": "LA_STUBHUB_CENTER",
    "Los Angeles Memorial Coliseum": "LA_COLISEUM", "Allegiant Stadium": "LV_ALLEGIANT",
    "Hard Rock Stadium": "MIA_HARD_ROCK", "U.S. Bank Stadium": "MIN_US_BANK",
    "Nissan Stadium": "TEN_NISSAN", "Mercedes-Benz Superdome": "NO_SUPERDOME",
    "Caesars Superdome": "NO_SUPERDOME", "MetLife Stadium": "NY_METLIFE",
    "Oakland-Alameda County Coliseum": "OAK_COLISEUM", "Ring Central Coliseum": "OAK_COLISEUM",
    "RingCentral Coliseum": "OAK_COLISEUM", "Lincoln Financial Field": "PHI_LINCOLN",
    "University of Phoenix Stadium": "ARI_STATE_FARM", "State Farm Stadium": "ARI_STATE_FARM",
    "Heinz Field": "PIT_ACRISURE", "Acrisure Stadium": "PIT_ACRISURE",
    "Qualcomm Stadium": "SD_QUALCOMM", "CenturyLink Field": "SEA_LUMEN", "Lumen Field": "SEA_LUMEN",
    "Levi's Stadium": "SF_LEVIS", "Raymond James Stadium": "TB_RAYMOND_JAMES",
    "FedExField": "WAS_NORTHWEST", "FedEx Field": "WAS_NORTHWEST", "Northwest Stadium": "WAS_NORTHWEST",
    "Wembley Stadium": "LON_WEMBLEY", "Twickenham Stadium": "LON_TWICKENHAM",
    "Tottenham Stadium": "LON_TOTTENHAM", "Tottenham Hotspur Stadium": "LON_TOTTENHAM",
    "Azteca Stadium": "MEX_AZTECA", "Estadio Azteca": "MEX_AZTECA", "Estadio Banorte": "MEX_AZTECA",
    "Allianz Arena": "MUN_ALLIANZ", "FC Bayern Munich Stadium": "MUN_ALLIANZ",
    "Deutsche Bank Park": "FRA_DEUTSCHE_BANK", "Olympiastadion": "BER_OLYMPIASTADION",
    "Olympiastadion Berlin": "BER_OLYMPIASTADION", "Arena Corinthians": "SAO_CORINTHIANS",
    "Corinthians Arena": "SAO_CORINTHIANS", "Neo Quimica Arena": "SAO_CORINTHIANS",
    "Croke Park": "DUB_CROKE_PARK", "Bernabeu": "MAD_BERNABEU", "Santiago Bernabeu": "MAD_BERNABEU",
    "Santiago Bernabeu Stadium": "MAD_BERNABEU", "Melbourne Cricket Ground": "MEL_MCG",
    "Maracana Stadium": "RIO_MARACANA", "Maracana": "RIO_MARACANA", "Stade de France": "PAR_STADE_DE_FRANCE",
}

# fallback when the name is new: nflverse stadium_id -> venue
ID_TO_VENUE = {
    "ATL00": "ATL_GEORGIA_DOME", "ATL97": "ATL_MERCEDES_BENZ", "BAL00": "BAL_MT_BANK",
    "BOS00": "NE_GILLETTE", "BUF00": "BUF_HIGHMARK", "BUF01": "BUF_HIGHMARK", "CAR00": "CAR_BANK_OF_AMERICA",
    "CHI98": "CHI_SOLDIER", "CIN00": "CIN_PAYCOR", "CLE00": "CLE_HUNTINGTON", "DAL00": "DAL_ATT",
    "DEN00": "DEN_MILE_HIGH", "DET00": "DET_FORD", "GNB00": "GB_LAMBEAU", "HOU00": "HOU_NRG",
    "IND00": "IND_LUCAS_OIL", "JAX00": "JAX_EVERBANK", "KAN00": "KC_ARROWHEAD", "LAX01": "LA_SOFI",
    "LAX97": "LA_STUBHUB_CENTER", "LAX99": "LA_COLISEUM", "VEG00": "LV_ALLEGIANT", "MIA00": "MIA_HARD_ROCK",
    "MIN01": "MIN_US_BANK", "NAS00": "TEN_NISSAN", "NOR00": "NO_SUPERDOME", "NYC01": "NY_METLIFE",
    "OAK00": "OAK_COLISEUM", "PHI00": "PHI_LINCOLN", "PHO00": "ARI_STATE_FARM", "PIT00": "PIT_ACRISURE",
    "SDG00": "SD_QUALCOMM", "SEA00": "SEA_LUMEN", "SFO01": "SF_LEVIS", "TAM00": "TB_RAYMOND_JAMES",
    "WAS00": "WAS_NORTHWEST", "LON00": "LON_WEMBLEY", "LON01": "LON_TWICKENHAM", "LON02": "LON_TOTTENHAM",
    "MEX00": "MEX_AZTECA", "GER00": "MUN_ALLIANZ", "MUN01": "MUN_ALLIANZ", "FRA00": "FRA_DEUTSCHE_BANK",
    "SAO00": "SAO_CORINTHIANS", "MAD01": "MAD_BERNABEU", "MEL00": "MEL_MCG", "RIO00": "RIO_MARACANA",
    "PAR00": "PAR_STADE_DE_FRANCE",
}

# games nflverse files under the home team's US stadium although they were played
# abroad (verified against the NFL's published 2025 international schedule)
GAME_VENUE_OVERRIDES = {
    "2025_01_KC_LAC": "SAO_CORINTHIANS",
    "2025_04_MIN_PIT": "DUB_CROKE_PARK",
    "2025_05_MIN_CLE": "LON_TOTTENHAM",
    "2025_06_DEN_NYJ": "LON_TOTTENHAM",
    "2025_07_LA_JAX": "LON_WEMBLEY",
    "2025_10_ATL_IND": "BER_OLYMPIASTADION",
    "2025_11_WAS_MIA": "MAD_BERNABEU",
}


def load_schedule_df():
    path = RAW / "nflverse" / "schedules" / "schedules.parquet"
    if path.exists():
        return pl.read_parquet(path)
    return nfl.load_schedules(True)


def kickoff_utc(gameday, gametime):
    if not gameday:
        return None
    hh, mm = (gametime or "13:00").split(":")[:2]
    d = datetime.strptime(gameday, "%Y-%m-%d").replace(hour=int(hh), minute=int(mm), tzinfo=ET)
    return d.astimezone(UTC)


def build_game_venues(sched):
    """One row per game: where it was really played, with coordinates and kickoff in UTC."""
    rows, warnings = [], []
    for g in sched.filter(pl.col("season") >= FIRST_SEASON).iter_rows(named=True):
        gid, name, sid = g["game_id"], g.get("stadium"), g.get("stadium_id")
        how = "override" if gid in GAME_VENUE_OVERRIDES else ("name" if name in NAME_TO_VENUE else "id")
        venue = GAME_VENUE_OVERRIDES.get(gid) or NAME_TO_VENUE.get(name) or ID_TO_VENUE.get(sid)
        ko = kickoff_utc(g["gameday"], g["gametime"])
        if venue is None:
            warnings.append(f"{gid}: unknown stadium '{name}' ({sid}) - add it to VENUES / NAME_TO_VENUE")
            lat = lon = city = country = rooftype = None
        else:
            lat, lon, city, country, rooftype = VENUES[venue]
            # sanity check: a 9:30 AM ET neutral-site kickoff is a European game
            if (g.get("location") == "Neutral" and (g["gametime"] or "").startswith("09:3")
                    and country == "USA"):
                warnings.append(f"{gid}: 9:30 AM ET neutral-site game mapped to a US stadium "
                                f"({name}) - probably played abroad; add to GAME_VENUE_OVERRIDES")
        rows.append({"game_id": gid, "season": g["season"], "week": g["week"],
                     "game_type": g["game_type"], "gameday": g["gameday"], "gametime_et": g["gametime"],
                     "kickoff_utc": ko.strftime("%Y-%m-%dT%H:%M:%SZ") if ko else None,
                     "home_team": g["home_team"], "away_team": g["away_team"],
                     "location": g.get("location"), "nflverse_stadium_id": sid, "nflverse_stadium": name,
                     "venue": venue, "venue_source": how, "lat": lat, "lon": lon, "city": city,
                     "country": country, "venue_roof_type": rooftype, "schedule_roof": g.get("roof"),
                     "surface": g.get("surface"), "espn_id": g.get("espn")})
    return pl.DataFrame(rows, infer_schema_length=None), warnings


def src_reference(full, cur):
    print("\n== reference tables (stadiums, game venues) ==")
    st = pl.DataFrame([{"venue": k, "lat": v[0], "lon": v[1], "city": v[2], "country": v[3],
                        "roof_type": v[4]} for k, v in VENUES.items()])
    n = write_parquet(st, REF / "stadiums.parquet")
    record("stadiums", "all", "ok", n, st.width, REF / "stadiums.parquet")
    gv, warnings = build_game_venues(load_schedule_df())
    n = write_parquet(gv, REF / "game_venues.parquet")
    record("game_venues", "all", "ok", n, gv.width, REF / "game_venues.parquet",
           note=f"{len(warnings)} warnings")
    for w in warnings:
        print("     WARNING:", w)


# ============================================================================ weather (Open-Meteo)
HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
               "precipitation", "rain", "snowfall", "snow_depth", "weather_code", "pressure_msl",
               "surface_pressure", "cloud_cover", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]
CORE_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall",
             "weather_code", "cloud_cover", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]
UNITS = {"temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
         "timezone": "GMT"}
OM_ENDPOINTS = {
    "weather_actual": "https://archive-api.open-meteo.com/v1/archive",
    "weather_forecast_archive": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "weather_forecast_live": "https://api.open-meteo.com/v1/forecast",
}


def om_fetch(endpoint, lats, lons, start, end, variables):
    params = dict(UNITS, latitude=",".join(f"{x:.4f}" for x in lats),
                  longitude=",".join(f"{x:.4f}" for x in lons),
                  start_date=start, end_date=end, hourly=",".join(variables))
    data, code = http_get_json(endpoint, params)
    if code == 400 and variables is not CORE_VARS:
        # an unsupported variable for this API/model: retry with the core set
        data, code = http_get_json(endpoint, dict(params, hourly=",".join(CORE_VARS)))
    if code != 200 or data is None:
        raise RuntimeError(f"Open-Meteo HTTP {code}: {data.get('_error') if isinstance(data, dict) else data}")
    return data if isinstance(data, list) else [data]


def om_rows(result, game, ko):
    """Hourly rows from 2h before to 5h after kickoff, with hour offsets."""
    h = result.get("hourly") or {}
    times = h.get("time") or []
    out = []
    for i, ts in enumerate(times):
        t = datetime.strptime(ts, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)
        off = (t - ko).total_seconds() / 3600
        if -2.0 <= off <= 5.0:
            row = {"game_id": game, "time_utc": ts, "hours_from_kickoff": round(off, 2),
                   "grid_lat": result.get("latitude"), "grid_lon": result.get("longitude"),
                   "elevation_m": result.get("elevation")}
            for k, v in h.items():
                if k != "time":
                    row[k] = v[i] if i < len(v) else None
            out.append(row)
    return out


def summarise_weather(hourly):
    """One row per game: conditions at kickoff and over the game (kickoff to +3.5h)."""
    if hourly.height == 0:
        return hourly
    num = [c for c in hourly.columns if c in HOURLY_VARS]
    during = hourly.filter((pl.col("hours_from_kickoff") >= -0.5) & (pl.col("hours_from_kickoff") <= 3.5))
    agg = [pl.col("elevation_m").first()]
    for c in num:
        if c in ("precipitation", "rain", "snowfall"):
            agg.append(pl.col(c).cast(pl.Float64).sum().alias(f"{c}_game_total"))
        elif c == "weather_code":
            agg.append(pl.col(c).cast(pl.Float64).max().alias("weather_code_game_max"))
        elif c == "wind_direction_10m":
            continue
        else:
            agg.append(pl.col(c).cast(pl.Float64).mean().alias(f"{c}_game_mean"))
            agg.append(pl.col(c).cast(pl.Float64).max().alias(f"{c}_game_max"))
    g = during.group_by("game_id").agg(agg)
    at_ko = (hourly.with_columns(pl.col("hours_from_kickoff").abs().alias("_d"))
             .sort(["game_id", "_d"]).group_by("game_id").first()
             .select(["game_id"] + [pl.col(c).alias(f"{c}_at_kickoff") for c in num]))
    return g.join(at_ko, on="game_id", how="left")


def src_weather(kind, full, cur, games=None):
    """kind: weather_actual (reanalysis, every game since 2016) or
    weather_forecast_archive (archived forecasts, games since WEATHER_FORECAST_FIRST)."""
    print(f"\n== {kind} (Open-Meteo) ==")
    endpoint = OM_ENDPOINTS[kind]
    folder = RAW / "weather" / kind
    hourly_path = folder / f"{kind}_hourly.parquet"
    gv_path = REF / "game_venues.parquet"
    if not gv_path.exists():
        src_reference(full, cur)
    gv = pl.read_parquet(gv_path).filter(pl.col("lat").is_not_null() & pl.col("kickoff_utc").is_not_null())
    now = now_utc()
    # actual weather: wait a week so the reanalysis has settled; forecasts: any past game
    lag = timedelta(days=7) if kind == "weather_actual" else timedelta(hours=6)
    gv = gv.with_columns(pl.col("kickoff_utc").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC").alias("ko"))
    gv = gv.filter(pl.col("ko") < now - lag)
    if kind == "weather_forecast_archive":
        gv = gv.filter(pl.col("gameday") >= WEATHER_FORECAST_FIRST)

    have = pl.read_parquet(hourly_path) if hourly_path.exists() and not full else None
    done = set(have["game_id"].unique().to_list()) if have is not None else set()
    todo = gv.filter(~pl.col("game_id").is_in(list(done)))
    if todo.height == 0:
        record(kind, "all", "skip", note="all past games already fetched")
    else:
        print(f"  fetching {todo.height} games...")
        # group games by UTC date window so one request covers many stadiums
        todo = todo.with_columns(
            (pl.col("ko") - pl.duration(hours=2)).dt.strftime("%Y-%m-%d").alias("d0"),
            (pl.col("ko") + pl.duration(hours=5)).dt.strftime("%Y-%m-%d").alias("d1"))
        new_rows, failed = [], []
        groups = todo.group_by(["d0", "d1"], maintain_order=True)
        for (d0, d1), grp in groups:
            recs = grp.to_dicts()
            for i in range(0, len(recs), 40):
                chunk = recs[i:i + 40]
                try:
                    res = om_fetch(endpoint, [r["lat"] for r in chunk], [r["lon"] for r in chunk],
                                   d0, d1, HOURLY_VARS)
                    for r, result in zip(chunk, res):
                        new_rows += om_rows(result, r["game_id"], r["ko"])
                except Exception as e:
                    failed += [(r["game_id"], str(e)[:150]) for r in chunk]
                time.sleep(POLITE_DELAY)
        if new_rows:
            new = rows_to_df(new_rows)
            allh = pl.concat([have, new], how="diagonal_relaxed") if have is not None else new
            n = write_parquet(allh, hourly_path)
            record(kind, "hourly", "ok", n, allh.width, hourly_path,
                   note=f"{len(set(r['game_id'] for r in new_rows))} new games")
        if failed:
            record(kind, "hourly", "error", note=f"{len(failed)} games failed, e.g. {failed[0][0]}: {failed[0][1]}")
    if hourly_path.exists():
        summ = summarise_weather(pl.read_parquet(hourly_path))
        sp = folder / f"{kind}_by_game.parquet"
        n = write_parquet(summ, sp)
        record(kind, "by_game", "ok", n, summ.width, sp)


def src_weather_actual(full, cur):
    src_weather("weather_actual", full, cur)


def src_weather_forecast_archive(full, cur):
    src_weather("weather_forecast_archive", full, cur)


# ============================================================================ ESPN game summaries
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"


def parse_espn_summary(game_id, espn_id, js):
    """Pull the pre-game parts out of an ESPN summary: predictor, game info, odds."""
    info = {"game_id": game_id, "espn_id": espn_id}
    info.update({f"predictor.{k}": v for k, v in flatten(js.get("predictor") or {}).items()})
    info.update({f"gameInfo.{k}": v for k, v in flatten(js.get("gameInfo") or {}).items()})
    hdr = js.get("header") or {}
    comp = (hdr.get("competitions") or [{}])[0]
    info["neutralSite"] = comp.get("neutralSite")
    info["date"] = comp.get("date")
    picks = []
    for i, p in enumerate(js.get("pickcenter") or []):
        row = {"game_id": game_id, "espn_id": espn_id, "provider_rank": i}
        row.update(flatten(p))
        picks.append(row)
    return info, picks


def src_espn_summaries(full, cur):
    print("\n== ESPN game summaries (pre-game win projection, odds, venue, weather) ==")
    raw_dir = RAW / "espn" / "summary_raw"
    gv_path = REF / "game_venues.parquet"
    if not gv_path.exists():
        src_reference(full, cur)
    gv = pl.read_parquet(gv_path).filter(pl.col("espn_id").is_not_null())
    gv = gv.with_columns(pl.col("kickoff_utc").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC").alias("ko"))
    gv = gv.filter(pl.col("ko") < now_utc() - timedelta(hours=6))
    fetched, failed = 0, []
    for r in gv.iter_rows(named=True):
        path = raw_dir / str(r["season"]) / f"{r['game_id']}__{r['espn_id']}.json.gz"
        if path.exists() and not full:
            continue
        try:
            js, code = http_get_json(ESPN_SUMMARY, {"event": r["espn_id"]}, ok_404=True)
            if code != 200 or js is None:
                failed.append((r["game_id"], code))
            else:
                write_gz_json(js, path)
                fetched += 1
        except Exception as e:
            failed.append((r["game_id"], str(e)[:100]))
        time.sleep(POLITE_DELAY)
        if fetched and fetched % 250 == 0:
            print(f"    ...{fetched} summaries saved")
    record("espn_summaries", "raw", "ok" if not failed else "error", fetched,
           note=f"{fetched} new; {len(failed)} failed" + (f", e.g. {failed[0]}" if failed else ""))

    # parse everything saved so far into tables
    infos, picks = [], []
    for f in sorted(raw_dir.glob("*/*.json.gz")):
        gid, eid = f.name.replace(".json.gz", "").split("__")
        try:
            i, p = parse_espn_summary(gid, eid, read_gz_json(f))
            infos.append(i)
            picks += p
        except Exception as e:
            print(f"     could not parse {f.name}: {e}")
    if infos:
        df = rows_to_df(infos)
        n = write_parquet(df, RAW / "espn" / "espn_game_info.parquet")
        record("espn_game_info", "all", "ok", n, df.width, RAW / "espn" / "espn_game_info.parquet")
    if picks:
        df = rows_to_df(picks)
        n = write_parquet(df, RAW / "espn" / "espn_pickcenter.parquet")
        record("espn_pickcenter", "all", "ok", n, df.width, RAW / "espn" / "espn_pickcenter.parquet")


# ============================================================================ Sleeper projections
SLEEPER_PROJ = "https://api.sleeper.app/projections/nfl/{season}/{week}"
SLEEPER_PROJ_V1 = "https://api.sleeper.app/v1/projections/nfl/{stype}/{season}/{week}"
SLEEPER_POSITIONS = ["QB", "RB", "WR", "TE"]


def _has_projection(stats):
    """Sleeper returns every player every week; players it doesn't project carry only
    draft-ranking fields (adp_dd_ppr = 1000 placeholder, pos_adp_dd_ppr). A real
    projection has at least one other field (gp, rec, rec_tgt, pts_ppr, ...)."""
    return any(not k.startswith(("adp_", "pos_adp_")) for k in (stats or {}))


def sleeper_week(season, week, stype):
    """Returns (rows, source) for one week. Tries the newer list endpoint, then v1."""
    params = [("season_type", stype)] + [("position[]", p) for p in SLEEPER_POSITIONS]
    js, code = http_get_json(SLEEPER_PROJ.format(season=season, week=week), params, ok_404=True)
    rows = []
    if code == 200 and isinstance(js, list) and js:
        for item in js:
            stats = item.get("stats") or {}
            if not _has_projection(stats):
                continue        # placeholder row (draft ranking only), not a projection
            row = {"season": season, "week": week, "season_type": stype}
            player = item.get("player") or {}
            for k, v in item.items():
                if not isinstance(v, (dict, list)):
                    row[k] = v
            for k, v in player.items():
                if not isinstance(v, (dict, list)):
                    row[f"player_{k}"] = v
            for k, v in stats.items():
                row[f"proj_{k}"] = v
            rows.append(row)
        return rows, "projections", js
    js1, code1 = http_get_json(SLEEPER_PROJ_V1.format(stype=stype, season=season, week=week), ok_404=True)
    if code1 == 200 and isinstance(js1, dict) and js1:
        for pid, stats in js1.items():
            if not _has_projection(stats):
                continue
            row = {"season": season, "week": week, "season_type": stype, "player_id": pid}
            for k, v in (stats or {}).items():
                row[f"proj_{k}"] = v
            rows.append(row)
        return rows, "v1", js1
    return [], f"none (HTTP {code}/{code1})", None


def src_sleeper_projections(full, cur):
    print("\n== Sleeper weekly projections ==")
    folder = RAW / "sleeper" / "projections"
    for season in range(FIRST_SEASON, cur + 1):
        path = folder / f"sleeper_projections_{season}.parquet"
        none_marker = folder / f"sleeper_projections_{season}.none"
        if (path.exists() or none_marker.exists()) and not full and season != cur:
            continue
        n_weeks = 17 if season <= 2020 else 18
        weeks = [("regular", w) for w in range(1, n_weeks + 1)] + [("post", w) for w in range(1, 5)]
        rows, cover = [], []
        for stype, w in weeks:
            try:
                r, src, raw = sleeper_week(season, w, stype)
                if raw is not None:
                    write_gz_json(raw, folder / "raw" / str(season) / f"{stype}_{w:02d}.json.gz")
                rows += r
                cover.append(f"{stype[0]}{w}:{len(r)}")
            except Exception:
                cover.append(f"{stype[0]}{w}:ERR")
            time.sleep(POLITE_DELAY)
        if rows:
            df = rows_to_df(rows)
            n = write_parquet(df, path)
            none_marker.unlink(missing_ok=True)
            weeks_with = sum(1 for c in cover if not c.endswith((":0", ":ERR")))
            record("sleeper_projections", season, "ok", n, df.width, path,
                   note=f"{weeks_with} of {len(weeks)} weeks have projections | " + " ".join(cover))
        else:
            path.unlink(missing_ok=True)          # drop any old file of empty placeholder rows
            none_marker.parent.mkdir(parents=True, exist_ok=True)
            none_marker.write_text("Sleeper returned no projections for this season\n")
            record("sleeper_projections", season, "empty", 0,
                   note="no projections for this season (marked; skipped unless --full)")


SLEEPER_CACHE = RAW / "sleeper" / "players_cache.json.gz"


def sleeper_players_json(max_age_hours=20):
    """Sleeper asks that the full player list (~5 MB) be fetched at most about once a day,
    so the weekly update and the daily snapshot share one cached copy."""
    if SLEEPER_CACHE.exists():
        age_h = (time.time() - SLEEPER_CACHE.stat().st_mtime) / 3600
        if age_h < max_age_hours:
            return read_gz_json(SLEEPER_CACHE), "cache"
    js, code = http_get_json("https://api.sleeper.app/v1/players/nfl")
    if code != 200 or not isinstance(js, dict):
        raise RuntimeError(f"HTTP {code}")
    write_gz_json(js, SLEEPER_CACHE)
    return js, "download"


def src_sleeper_players(full, cur):
    print("\n== Sleeper players (IDs, status, depth chart order) ==")
    try:
        js, how = sleeper_players_json()
    except Exception as e:
        record("sleeper_players", "current", "error", note=str(e))
        return
    rows = []
    for pid, p in js.items():
        row = {"sleeper_player_id": pid}
        for k, v in p.items():
            row[k] = "|".join(map(str, v)) if isinstance(v, list) else (json.dumps(v) if isinstance(v, dict) else v)
        rows.append(row)
    df = rows_to_df(rows)
    path = RAW / "sleeper" / "sleeper_players.parquet"
    n = write_parquet(df, path)
    record("sleeper_players", "current", "ok", n, df.width, path)


# ============================================================================ snapshots ("right now" data)
def snapshot():
    """Save data that has no history you can download later. Schedule this daily."""
    ts = stamp()
    cur = current_season()
    print(f"Snapshot {ts}")
    # 1. ESPN injury report (all teams)
    try:
        js, code = http_get_json("https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries")
        if code == 200 and js:
            write_gz_json(js, SNAP / "espn_injuries" / f"espn_injuries_{ts}.json.gz")
            record("snap_espn_injuries", ts, "ok")
        else:
            record("snap_espn_injuries", ts, "error", note=f"HTTP {code}")
    except Exception as e:
        record("snap_espn_injuries", ts, "error", note=str(e))
    # 2. Sleeper players (injury status, depth chart order, team) - at most one download/day
    try:
        js, how = sleeper_players_json()
        if how == "cache" and any((SNAP / "sleeper_players").glob(f"sleeper_players_{ts[:8]}*")):
            record("snap_sleeper_players", ts, "skip", note="already saved today (Sleeper: ~1 download/day)")
        else:
            slim = {pid: {k: p.get(k) for k in ("full_name", "team", "position", "status", "injury_status",
                                                 "injury_body_part", "injury_start_date", "injury_notes",
                                                 "practice_participation", "practice_description",
                                                 "depth_chart_position", "depth_chart_order",
                                                 "gsis_id", "espn_id", "news_updated", "active")}
                    for pid, p in js.items() if p.get("position") in ("QB", "RB", "WR", "TE", "FB")}
            write_gz_json(slim, SNAP / "sleeper_players" / f"sleeper_players_{ts}.json.gz")
            record("snap_sleeper_players", ts, "ok", len(slim))
    except Exception as e:
        record("snap_sleeper_players", ts, "error", note=str(e))
    # 3. Sleeper projections for the current week
    try:
        state, _ = http_get_json("https://api.sleeper.app/v1/state/nfl")
        week = int((state or {}).get("week") or 0)
        stype = (state or {}).get("season_type") or "regular"
        if week > 0:
            rows, src, raw = sleeper_week(cur, week, "regular" if stype == "regular" else "post")
            if raw is not None:
                write_gz_json(raw, SNAP / "sleeper_projections" / f"sleeper_proj_{cur}_w{week:02d}_{ts}.json.gz")
            record("snap_sleeper_projections", f"{cur} wk{week}", "ok" if rows else "empty", len(rows))
    except Exception as e:
        record("snap_sleeper_projections", ts, "error", note=str(e))
    # 4. weather forecasts for games in the next 8 days
    try:
        sched = nfl.load_schedules(cur)
        gv, _ = build_game_venues(sched)
        gv = gv.filter(pl.col("lat").is_not_null())
        now = now_utc()
        rows = []
        for r in gv.iter_rows(named=True):
            ko = datetime.strptime(r["kickoff_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
            if not (now < ko < now + timedelta(days=8)):
                continue
            d0 = (ko - timedelta(hours=2)).strftime("%Y-%m-%d")
            d1 = (ko + timedelta(hours=5)).strftime("%Y-%m-%d")
            res = om_fetch(OM_ENDPOINTS["weather_forecast_live"], [r["lat"]], [r["lon"]], d0, d1, HOURLY_VARS)
            for row in om_rows(res[0], r["game_id"], ko):
                row["forecast_made_utc"] = ts
                rows.append(row)
            time.sleep(POLITE_DELAY)
        if rows:
            df = rows_to_df(rows)
            path = SNAP / "weather_forecasts" / f"forecasts_{ts}.parquet"
            write_parquet(df, path)
            record("snap_weather_forecasts", ts, "ok", df.height, df.width, path)
        else:
            record("snap_weather_forecasts", ts, "empty", 0, note="no games in the next 8 days")
    except Exception as e:
        record("snap_weather_forecasts", ts, "error", note=str(e))
    # 5. current-season nflverse injury report as it stands right now (the table itself
    #    has no timestamps, so this is the only way to know what was known when).
    #    Depth charts are NOT snapshotted: since 2025 nflverse stores a dated copy daily.
    for name, loader in (("injuries", nfl.load_injuries),):
        try:
            df = loader(cur)
            path = SNAP / f"nflverse_{name}" / f"{name}_{cur}_{ts}.parquet"
            write_parquet(df, path)
            record(f"snap_nflverse_{name}", ts, "ok", df.height, df.width, path)
        except Exception as e:
            record(f"snap_nflverse_{name}", ts, "error", note=str(e).splitlines()[0])


# ============================================================================ catalog
def write_catalog():
    """A plain list of every table on disk: rows, columns, seasons."""
    rows = []
    for p in sorted(RAW.rglob("*.parquet")) + sorted(REF.rglob("*.parquet")):
        try:
            lf = pl.scan_parquet(p)
            schema = lf.collect_schema()
            n = lf.select(pl.len()).collect().item()
            seasons = ""
            if "season" in schema:
                s = lf.select(pl.col("season").cast(pl.Utf8).min().alias("a"),
                              pl.col("season").cast(pl.Utf8).max().alias("b")).collect()
                seasons = f"{s['a'][0]}-{s['b'][0]}"
            rows.append({"table": p.stem, "path": str(p.relative_to(HERE)), "rows": n,
                         "columns": len(schema), "seasons": seasons,
                         "size_mb": round(p.stat().st_size / 1e6, 2)})
        except Exception as e:
            rows.append({"table": p.stem, "path": str(p.relative_to(HERE)), "rows": None,
                         "columns": None, "seasons": f"unreadable: {e}", "size_mb": None})
    df = pl.DataFrame(rows, infer_schema_length=None)
    _retry_io(lambda: df.write_csv(CATALOG), CATALOG)
    return df


# ============================================================================ main
SOURCES = {
    "nflverse": src_nflverse,
    "espn_archive": src_espn_archive,
    "reference": src_reference,
    "weather_actual": src_weather_actual,
    "weather_forecast_archive": src_weather_forecast_archive,
    "espn_summaries": src_espn_summaries,
    "sleeper_projections": src_sleeper_projections,
    "sleeper_players": src_sleeper_players,
}


def main():
    ap = argparse.ArgumentParser(description="Download all data for the NFL receptions model.")
    ap.add_argument("--full", action="store_true", help="re-download every season, not just the current one")
    ap.add_argument("--only", default="", help="comma-separated source names (see --list)")
    ap.add_argument("--snapshot", action="store_true", help="save right-now data (schedule daily)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print("Sources:", ", ".join(SOURCES))
        return
    for d in (RAW, REF, SNAP):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if args.snapshot:
            snapshot()
        else:
            cur = current_season()
            names = [s.strip() for s in args.only.split(",") if s.strip()] or list(SOURCES)
            bad = [n for n in names if n not in SOURCES]
            if bad:
                raise SystemExit(f"Unknown source(s): {bad}. Use --list.")
            print(f"Current season: {cur}   first season: {FIRST_SEASON}   mode: {'FULL' if args.full else 'update'}")
            for n in names:
                try:
                    SOURCES[n](args.full, cur)
                except Exception as e:
                    record(n, "-", "error", note=f"{type(e).__name__}: {e}")
                    traceback.print_exc()
            cat = write_catalog()
            print(f"\nCatalog: {len(cat)} tables, {cat['size_mb'].sum():.0f} MB  -> {CATALOG.relative_to(HERE)}")
    finally:
        save_manifest()
    errors = [r for r in _manifest_rows if r["status"] == "error"]
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min.  {len(errors)} error(s).")
    for r in errors:
        print(f"  ERROR {r['source']} {r['part']}: {r['note']}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
