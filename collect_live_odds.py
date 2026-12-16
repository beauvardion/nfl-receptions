# =============================================================================
#  NFL RECEPTIONS PROPS - LIVE ODDS COLLECTOR (The Odds API, free plan friendly)
#
#  WHAT IT DOES
#    Every time it runs, it checks the NFL schedule (free), works out which
#    snapshots are due, pulls only those, saves the raw JSON, and exits.
#    Snapshots per game, in priority order (cheapest-to-skip last):
#       close        ~10 min before kickoff     main + alternate lines
#       morning      10 AM ET game day (or 3h   main + alternate lines
#                    before kickoff if earlier;  (same rule as your historical pull)
#       inactives    ~75 min before kickoff      main line
#       early        first time props appear     main line  (probing is free
#                    (checked every 6h from 4      until a book posts props)
#                    days out)
#       day_before   24h before kickoff          main line
#       close_2 / morning_2   same as close/morning, second set of US books (us2)
#       pre_30       30 min before kickoff       main line
#    Plus spreads/totals for all games once on each game-day morning.
#    A budget planner turns snapshots on/off so you never run out of credits
#    before the next monthly reset. Unused credits flow to lower tiers.
#
#  KEYS - never typed into this file in the GitHub copy (the repository is public).
#    On GitHub the workflow reads them from the repository secret ODDS_API_KEYS
#    (one key per line, key 1 first). On a laptop they can go in odds_api_keys.txt
#    next to this script (one per line, same order; that file is never committed),
#    or in the environment variable ODDS_API_KEYS / ODDS_API_KEY.
#
#  ON GITHUB this runs every 15 minutes (GitHub's scheduler can also start a few
#  minutes late), so the "close" and "pre_30" windows are widened there: a 9-minute
#  window would often be missed. The game-day morning snapshot (the one every pick
#  is priced at) already has a 90-minute window and is unchanged.
#
#  OTHER COMMANDS
#    python collect_live_odds.py --once     one pass, then exit
#    python collect_live_odds.py --build    builds CSVs from everything saved
#    python collect_live_odds.py --status   shows credits, plan, missed snapshots
# =============================================================================

API_KEYS = [
    "PASTE_KEY_1_HERE",      # leave as is: keys come from the secret / odds_api_keys.txt
    "PASTE_KEY_2_HERE",
]

MONTHLY_CREDITS_PER_KEY = 500
QUOTA_RESET_DAY = 1          # day of month your credits reset (check your account page)
KEEP_IN_RESERVE = 10         # never plan to spend the last N credits

PRIMARY_REGIONS = "us"       # main set of books
PRIMARY_BOOKMAKERS = ""      # optional: up to 10 book keys instead of a region (same cost)
SECONDARY_REGIONS = "us2"    # extra books, only used when the budget allows

STOP_AFTER = "2027-02-28"    # collector does nothing after this date (ET)

MAIN = "player_receptions"
ALT = "player_receptions_alternate"
LINE_MARKETS = "spreads,totals"

# name, markets, which books, priority order = list order
TIERS = [
    ("close",      [MAIN, ALT], "primary"),
    ("morning",    [MAIN, ALT], "primary"),
    ("inactives",  [MAIN],      "primary"),
    ("early",      [MAIN],      "primary"),
    ("day_before", [MAIN],      "primary"),
    ("close_2",    [MAIN, ALT], "secondary"),
    ("morning_2",  [MAIN, ALT], "secondary"),
    ("pre_30",     [MAIN],      "primary"),
]

# =============================================================================
#  Nothing below here needs to be changed
# =============================================================================

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

API_BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
UTC = timezone.utc
ET = ZoneInfo("America/New_York")
ON_GITHUB = os.environ.get("GITHUB_ACTIONS") == "true"

HERE = Path(__file__).resolve().parent
KEY_FILE = HERE / "odds_api_keys.txt"
LIVE_DIR = HERE / "odds_data" / "live"
PROPS_DIR = LIVE_DIR / "raw_props"
LINES_DIR = LIVE_DIR / "raw_lines"
STATE_FILE = LIVE_DIR / "state.json"
LOG_FILE = LIVE_DIR / "pull_log.csv"
LOCK_FILE = LIVE_DIR / "running.lock"
PROPS_CSV = LIVE_DIR / "live_receptions_odds.csv"
LINES_CSV = LIVE_DIR / "live_game_lines.csv"

EVENTS_REFRESH = timedelta(minutes=60)
EARLY_START = timedelta(hours=96)     # start probing for posted props
EARLY_RETRY = timedelta(hours=6)
EARLY_DEADLINE = timedelta(hours=30)  # after this it's the day_before tier's job
TIER_NAMES = [t[0] for t in TIERS]
TIER_BY_NAME = {t[0]: t for t in TIERS}

# playoff rounds, days after the Week 18 Sunday, expected games (for budgeting only)
PLAYOFF_ROUNDS = [(7, 6), (14, 4), (21, 2), (35, 1)]


# ---------------------------------------------------------------- time helpers
def now_utc():
    return datetime.now(UTC)


def iso(dt):
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def et(dt):
    return dt.astimezone(ET)


def next_reset(t):
    """Next quota reset (midnight UTC on QUOTA_RESET_DAY) after time t."""
    y, m = t.year, t.month
    cand = datetime(y, m, QUOTA_RESET_DAY, tzinfo=UTC)
    if cand <= t:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        cand = datetime(y, m, QUOTA_RESET_DAY, tzinfo=UTC)
    return cand


def last_reset(t):
    nr = next_reset(t)
    y, m = (nr.year - 1, 12) if nr.month == 1 else (nr.year, nr.month - 1)
    return datetime(y, m, QUOTA_RESET_DAY, tzinfo=UTC)


def morning_time(ko):
    """10 AM ET on game day, but at least 3 hours before kickoff."""
    k = et(ko)
    morning = k.replace(hour=10, minute=0, second=0, microsecond=0)
    return min(morning, k - timedelta(hours=3)).astimezone(UTC)


def window(tier, ko):
    """(earliest, latest) moment the tier's snapshot may be taken."""
    if tier in ("close", "close_2"):
        return ko - timedelta(minutes=25 if ON_GITHUB else 10), ko - timedelta(minutes=1)
    if tier == "pre_30":
        return ko - timedelta(minutes=45 if ON_GITHUB else 30), ko - timedelta(minutes=15)
    if tier == "inactives":
        return ko - timedelta(minutes=75), ko - timedelta(minutes=35)
    if tier in ("morning", "morning_2"):
        m = morning_time(ko)
        return m, min(m + timedelta(minutes=90), ko - timedelta(minutes=100))
    if tier == "day_before":
        return ko - timedelta(hours=24), ko - timedelta(hours=18)
    if tier == "early":
        return ko - EARLY_START, ko - EARLY_DEADLINE
    raise ValueError(tier)


def n_region_units(which):
    if which == "primary" and PRIMARY_BOOKMAKERS.strip():
        n = len([b for b in PRIMARY_BOOKMAKERS.split(",") if b.strip()])
        return (n + 9) // 10
    regs = PRIMARY_REGIONS if which == "primary" else SECONDARY_REGIONS
    return len([r for r in regs.split(",") if r.strip()])


def tier_cost(tier):
    _, markets, which = TIER_BY_NAME[tier]
    return len(markets) * n_region_units(which)


# ---------------------------------------------------------------- state
def load_state():
    for d in (PROPS_DIR, LINES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"events": {}, "events_fetched": None, "done": {}, "early_tries": {},
            "lines_pulled": [], "keys": {}}


def save_state(st):
    # retries because OneDrive / antivirus can briefly lock files while syncing
    tmp = STATE_FILE.with_suffix(".tmp")
    for attempt in range(10):
        try:
            tmp.write_text(json.dumps(st, indent=1))
            tmp.replace(STATE_FILE)
            return
        except PermissionError:
            time.sleep(1 + attempt)
    raise PermissionError(f"Could not save {STATE_FILE} (file locked by another program)")


def load_keys():
    keys = [k.strip() for k in API_KEYS if k.strip() and not k.startswith("PASTE_")]
    env = os.environ.get("ODDS_API_KEYS", "") + "\n" + os.environ.get("ODDS_API_KEY", "")
    for k in env.replace(",", "\n").splitlines():
        if k.strip() and k.strip() not in keys:
            keys.append(k.strip())
    if KEY_FILE.exists():
        for line in KEY_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line not in keys:
                keys.append(line)
    if not keys:
        raise SystemExit("No API key found. On GitHub: add the repository secret ODDS_API_KEYS. "
                         "On a laptop: put the keys in odds_api_keys.txt, one per line.")
    return keys


def key_label(k):
    """Short fingerprint of a key, so keys are never written to disk."""
    return "key_" + hashlib.sha1(k.encode()).hexdigest()[:8]


def credits_left(st, key, t):
    """Best estimate of a key's remaining credits right now."""
    info = st["keys"].get(key_label(key))
    if not info:
        return MONTHLY_CREDITS_PER_KEY
    seen = parse_iso(info["seen_at"])
    if seen < last_reset(t):          # a reset happened since we last looked
        return MONTHLY_CREDITS_PER_KEY
    return info["remaining"]


def total_credits(st, keys, t):
    return sum(credits_left(st, k, t) for k in keys)


# ---------------------------------------------------------------- API
class OutOfCredits(Exception):
    pass


def api_get(st, keys, path, params, cost_hint=0):
    """GET with the first key (in API_KEYS order) that still has enough credits.
    Returns (json, cost)."""
    t = now_utc()
    for key in keys:
        if cost_hint and credits_left(st, key, t) < cost_hint:
            continue
        for attempt in range(4):
            try:
                resp = requests.get(API_BASE + path, params=dict(params, apiKey=key), timeout=30)
            except requests.RequestException as e:
                print(f"  network error: {type(e).__name__}")      # (the message would contain the key)
                time.sleep(2 ** attempt)
                continue
            cost = int(float(resp.headers.get("x-requests-last", 0) or 0))
            if resp.headers.get("x-requests-remaining") is not None:
                st["keys"][key_label(key)] = {
                    "remaining": int(float(resp.headers["x-requests-remaining"])),
                    "seen_at": iso(now_utc())}
            if resp.status_code == 200:
                return resp.json(), cost
            body = resp.text[:300]
            if resp.status_code == 429 and "OUT_OF_USAGE_CREDITS" not in body:
                time.sleep(2 ** attempt)
                continue
            if "OUT_OF_USAGE_CREDITS" in body or "quota" in body.lower():
                st["keys"][key_label(key)] = {"remaining": 0, "seen_at": iso(now_utc())}
                break                      # try the next key
            if resp.status_code == 401:
                print(f"  key {key_label(key)} rejected (401): {body}")
                break
            print(f"  HTTP {resp.status_code}: {body}")
            return None, cost
    if cost_hint:
        raise OutOfCredits()
    return None, 0


def refresh_events(st, keys, force=False):
    t = now_utc()
    fetched = st.get("events_fetched")
    if not force and fetched and t - parse_iso(fetched) < EVENTS_REFRESH:
        return
    data, _ = api_get(st, keys, f"/sports/{SPORT}/events", {})   # free
    if data is None:
        print("  could not refresh schedule; using saved copy")
        return
    for ev in data:
        st["events"][ev["id"]] = {k: ev[k] for k in ("id", "commence_time", "home_team", "away_team")}
    st["events_fetched"] = iso(t)


# ---------------------------------------------------------------- budget planner
def playoff_placeholders(st, t, period_end):
    """Fake games for playoff rounds not yet on the schedule, so budget is saved for them."""
    kos = sorted(parse_iso(e["commence_time"]) for e in st["events"].values())
    reg = [k for k in kos if et(k).month in (9, 10, 11, 12) or (et(k).month == 1 and et(k).day <= 12)]
    if not reg:
        return []
    last = et(max(reg))
    if last.month != 1:
        # Week 18 not listed yet: assume the second Sunday of January
        d = datetime(last.year + 1, 1, 1, 13, tzinfo=ET)
        d += timedelta(days=(6 - d.weekday()) % 7 + 7)
        last = d
    wk18 = last.replace(hour=13, minute=0, second=0, microsecond=0)
    fakes = []
    for days, n in PLAYOFF_ROUNDS:
        d = wk18 + timedelta(days=days)
        real = sum(1 for k in kos if abs((et(k).date() - d.date()).days) <= 3)
        for i in range(max(0, n - real)):
            ko = (d + timedelta(hours=3 * (i % 3), days=-(i // 3))).astimezone(UTC)
            if t < ko < period_end:
                fakes.append(("_fake_%s_%d" % (d.date(), i), ko))
    return fakes


def plan(st, keys, t=None):
    """Return the set of (event_id, tier) snapshots the budget can afford this period."""
    t = t or now_utc()
    period_end = next_reset(t)
    budget = total_credits(st, keys, t) - KEEP_IN_RESERVE * len(keys)

    # games whose snapshots could fall before the reset (early ones start 4 days out)
    horizon = period_end + EARLY_START
    games = [(eid, parse_iso(e["commence_time"])) for eid, e in st["events"].items()]
    games = [(eid, ko) for eid, ko in games if t < ko < horizon]
    games += playoff_placeholders(st, t, horizon)
    games.sort(key=lambda g: g[1])

    # game lines: one call per game-day morning still ahead
    line_days = {et(ko).date() for _, ko in games
                 if t < morning_time(ko) < period_end
                 and et(ko).date().isoformat() not in st["lines_pulled"]}
    lines_cost = len(line_days) * len(LINE_MARKETS.split(",")) * n_region_units("primary")

    def pending(tier):
        out = []
        for eid, ko in games:
            if tier in st["done"].get(eid, {}):
                continue
            lo, hi = window(tier, ko)
            if hi > t and lo < period_end:
                out.append((eid, ko))
        return out

    allowed, spent = set(), 0
    for i, tier in enumerate(TIER_NAMES):
        if TIER_BY_NAME[tier][2] == "secondary" and not SECONDARY_REGIONS.strip():
            continue
        pend = pending(tier)
        cost = tier_cost(tier) * len(pend) + (lines_cost if tier == "morning" else 0)
        if spent + cost <= budget:
            allowed |= {(eid, tier) for eid, _ in pend}
            spent += cost
            continue
        # partial: fund this tier for the soonest games, then stop
        left = budget - spent - (lines_cost if tier == "morning" else 0)
        for eid, ko in pend:
            if left >= tier_cost(tier):
                allowed.add((eid, tier))
                left -= tier_cost(tier)
        break
    return allowed, budget, spent


# ---------------------------------------------------------------- pulls
def log_pull(row):
    for attempt in range(10):
        try:
            new = not LOG_FILE.exists()
            with LOG_FILE.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["pulled_at_utc", "kind", "event_id", "matchup", "kickoff_utc",
                                "tier", "minutes_before_kickoff", "n_books", "markets_returned",
                                "credits_used", "credits_left_total"])
                w.writerow(row)
            return
        except PermissionError:      # e.g. pull_log.csv open in Excel, or OneDrive syncing
            time.sleep(1 + attempt)
    print("  could not write pull_log.csv (is it open in Excel?)")


def pull_props(st, keys, eid, tier):
    ev = st["events"][eid]
    ko = parse_iso(ev["commence_time"])
    t = now_utc()
    if t >= ko - timedelta(seconds=60):
        return "too_late"
    _, markets, which = TIER_BY_NAME[tier]
    params = {"markets": ",".join(markets), "oddsFormat": "american", "dateFormat": "iso"}
    if which == "primary" and PRIMARY_BOOKMAKERS.strip():
        params["bookmakers"] = PRIMARY_BOOKMAKERS.strip()
    else:
        params["regions"] = PRIMARY_REGIONS if which == "primary" else SECONDARY_REGIONS
    data, cost = api_get(st, keys, f"/sports/{SPORT}/events/{eid}/odds", params,
                         cost_hint=tier_cost(tier))
    if data is None:
        return "error"
    books = data.get("bookmakers") or []
    mk = sorted({m["key"] for b in books for m in b.get("markets", [])})
    matchup = f"{ev['away_team']} @ {ev['home_team']}"
    mins = round((ko - t).total_seconds() / 60, 1)
    log_pull([iso(t), "props", eid, matchup, ev["commence_time"], tier, mins, len(books),
              "|".join(mk), cost, total_credits(st, keys, now_utc())])
    if not books:
        return "empty"
    data["_meta"] = {"tier": tier, "pulled_at": iso(t), "minutes_before_kickoff": mins,
                     "params": {k: v for k, v in params.items()}}
    fname = f"{eid}__{tier}__{t.strftime('%Y%m%dT%H%M%SZ')}.json"
    (PROPS_DIR / fname).write_text(json.dumps(data))
    print(f"  {tier:<10} {matchup:<46} {mins:>6} min to KO  books={len(books)}  cost={cost}")
    return "ok"


def pull_lines(st, keys, day):
    t = now_utc()
    params = {"markets": LINE_MARKETS, "oddsFormat": "american", "dateFormat": "iso"}
    if PRIMARY_BOOKMAKERS.strip():
        params["bookmakers"] = PRIMARY_BOOKMAKERS.strip()
    else:
        params["regions"] = PRIMARY_REGIONS
    cost_hint = len(LINE_MARKETS.split(",")) * n_region_units("primary")
    data, cost = api_get(st, keys, f"/sports/{SPORT}/odds", params, cost_hint=cost_hint)
    if data is None:
        return
    fname = f"lines__{t.strftime('%Y%m%dT%H%M%SZ')}.json"
    (LINES_DIR / fname).write_text(json.dumps({"pulled_at": iso(t), "data": data}))
    st["lines_pulled"].append(day)
    log_pull([iso(t), "game_lines", "", f"{len(data)} games", "", "morning", "", "", LINE_MARKETS,
              cost, total_credits(st, keys, now_utc())])
    print(f"  game lines for {len(data)} games  cost={cost}")


def run_once(keys):
    t = now_utc()
    if et(t).date().isoformat() > STOP_AFTER:
        print("Season collection window is over. Nothing to do.")
        return
    st = load_state()
    refresh_events(st, keys)
    allowed, budget, planned = plan(st, keys, t)

    due = []
    for eid, ev in st["events"].items():
        ko = parse_iso(ev["commence_time"])
        if ko <= t:
            continue
        for tier in TIER_NAMES:
            if tier in st["done"].get(eid, {}) or (eid, tier) not in allowed:
                continue
            lo, hi = window(tier, ko)
            if not (lo <= t <= hi):
                continue
            if tier == "early":
                last = st["early_tries"].get(eid)
                if last and t - parse_iso(last) < EARLY_RETRY:
                    continue
            due.append((ko, eid, tier))
    due.sort(key=lambda x: (x[0], TIER_NAMES.index(x[2])))

    # kickoff times can move (flex games): re-check the schedule before close-type pulls
    if any(tier in ("close", "close_2", "pre_30", "inactives") for _, _, tier in due):
        refresh_events(st, keys, force=True)

    try:
        for ko, eid, tier in due:
            ko_now = parse_iso(st["events"][eid]["commence_time"])
            lo, hi = window(tier, ko_now)
            if not (lo <= now_utc() <= hi):
                continue                       # kickoff moved; wait for the new window
            if tier in ("morning",):
                day = et(ko_now).date().isoformat()
                if day not in st["lines_pulled"]:
                    pull_lines(st, keys, day)
            result = pull_props(st, keys, eid, tier)
            if tier == "early" and result == "empty":
                st["early_tries"][eid] = iso(now_utc())   # props not posted yet: free, retry later
            elif result in ("ok", "empty"):
                st["done"].setdefault(eid, {})[tier] = iso(now_utc())
            save_state(st)
    except OutOfCredits:
        print("  out of credits on every key; stopping until the next reset")
    save_state(st)
    if not due:
        print(f"{et(t):%a %b %d %I:%M %p} ET  nothing due  "
              f"(credits left {total_credits(st, keys, t)}, planned spend {planned})")


# ---------------------------------------------------------------- reports
def status(keys):
    st = load_state()
    refresh_events(st, keys, force=True)
    save_state(st)
    t = now_utc()
    allowed, budget, planned = plan(st, keys, t)
    print(f"Now: {et(t):%a %b %d %I:%M %p} ET     next credit reset: {next_reset(t):%b %d}")
    for k in keys:
        print(f"  key {key_label(k)}: ~{credits_left(st, k, t)} credits left")
    print(f"Budget this period: {budget}   planned spend: {planned}")
    upcoming = sorted((parse_iso(e["commence_time"]), eid) for eid, e in st["events"].items()
                      if parse_iso(e["commence_time"]) > t and parse_iso(e["commence_time"]) < next_reset(t))
    print(f"\nGames before reset: {len(upcoming)}  (+ {len(playoff_placeholders(st, t, next_reset(t)))} "
          f"playoff games not yet scheduled)")
    print("Snapshots funded per tier:")
    for tier in TIER_NAMES:
        n = sum(1 for _, eid in upcoming if (eid, tier) in allowed)
        print(f"  {tier:<11} {n:>3} / {len(upcoming)}   ({tier_cost(tier)} credit(s) each)")
    missed = []
    for eid, ev in st["events"].items():
        ko = parse_iso(ev["commence_time"])
        if ko < t and ko > t - timedelta(days=14) and "close" not in st["done"].get(eid, {}):
            missed.append(f"{et(ko):%b %d} {ev['away_team']} @ {ev['home_team']}")
    if missed:
        print("\nGames in the last 14 days with NO close snapshot:")
        for m in missed:
            print("  " + m)


def discover(keys):
    st = load_state()
    refresh_events(st, keys, force=True)
    t = now_utc()
    nxt = min((e for e in st["events"].values() if parse_iso(e["commence_time"]) > t),
              key=lambda e: e["commence_time"], default=None)
    if not nxt:
        print("No upcoming games.")
        return
    regions = ",".join(r for r in (PRIMARY_REGIONS, SECONDARY_REGIONS) if r.strip())
    data, cost = api_get(st, keys, f"/sports/{SPORT}/events/{nxt['id']}/markets",
                         {"regions": regions})
    save_state(st)
    print(f"{nxt['away_team']} @ {nxt['home_team']}   (cost {cost})")
    if not data:
        print("No market data returned.")
        return
    for b in data.get("bookmakers", []):
        keys_ = {m["key"] for m in b.get("markets", [])}
        flags = [m for m in (MAIN, ALT) if m in keys_]
        print(f"  {b['key']:<22} {', '.join(flags) or '-'}")


def build_csv():
    cols = ["event_id", "kickoff_et", "away_team", "home_team", "tier", "pulled_at_utc",
            "minutes_before_kickoff", "bookmaker", "book_last_update", "market", "player",
            "side", "line", "price_american", "price_decimal", "implied_prob"]
    rows = []
    for f in sorted(PROPS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        meta = d.get("_meta", {})
        ko = parse_iso(d["commence_time"])
        for b in d.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    p = o.get("price")
                    dec = (1 + (p / 100 if p > 0 else 100 / abs(p))) if p else None
                    rows.append({
                        "event_id": d["id"], "kickoff_et": et(ko).strftime("%Y-%m-%d %H:%M"),
                        "away_team": d.get("away_team"), "home_team": d.get("home_team"),
                        "tier": meta.get("tier"), "pulled_at_utc": meta.get("pulled_at"),
                        "minutes_before_kickoff": meta.get("minutes_before_kickoff"),
                        "bookmaker": b.get("key"),
                        "book_last_update": m.get("last_update") or b.get("last_update"),
                        "market": m.get("key"), "player": o.get("description"),
                        "side": o.get("name"), "line": o.get("point"), "price_american": p,
                        "price_decimal": round(dec, 4) if dec else None,
                        "implied_prob": round(1 / dec, 4) if dec else None})
    with PROPS_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    lcols = ["pulled_at_utc", "event_id", "kickoff_et", "away_team", "home_team", "bookmaker",
             "market", "team", "point", "price_american"]
    lrows = []
    for f in sorted(LINES_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        for ev in d["data"]:
            for b in ev.get("bookmakers", []):
                for m in b.get("markets", []):
                    for o in m.get("outcomes", []):
                        lrows.append({"pulled_at_utc": d["pulled_at"], "event_id": ev["id"],
                                      "kickoff_et": et(parse_iso(ev["commence_time"])).strftime("%Y-%m-%d %H:%M"),
                                      "away_team": ev["away_team"], "home_team": ev["home_team"],
                                      "bookmaker": b["key"], "market": m["key"], "team": o.get("name"),
                                      "point": o.get("point"), "price_american": o.get("price")})
    with LINES_CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=lcols)
        w.writeheader()
        w.writerows(lrows)
    print(f"Saved {PROPS_CSV.name}: {len(rows)} rows from {len(list(PROPS_DIR.glob('*.json')))} snapshots")
    print(f"Saved {LINES_CSV.name}: {len(lrows)} rows")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="one pass, then exit (for Task Scheduler / GitHub)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()

    for d in (PROPS_DIR, LINES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.build:
        build_csv()
        return
    keys = load_keys()
    if args.status:
        status(keys)
        return
    if args.discover:
        discover(keys)
        return

    # lock so two overlapping runs never double-spend
    if LOCK_FILE.exists() and time.time() - LOCK_FILE.stat().st_mtime < 600:
        print("Another run is in progress; exiting.")
        return
    LOCK_FILE.write_text(str(os.getpid()))
    try:
        if args.once:
            run_once(keys)
        else:
            print("Running continuously. Leave this window open. Ctrl+C to stop.")
            while True:
                run_once(keys)
                LOCK_FILE.write_text(str(os.getpid()))
                time.sleep(60)
    finally:
        LOCK_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
