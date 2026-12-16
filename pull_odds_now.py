# =============================================================================
#  NFL RECEPTIONS MODEL - PULL CURRENT PROPS NOW (on demand)
#
#  WHAT IT DOES
#    The scheduled collector (collect_live_odds.py) takes snapshots at set times: when props
#    first appear, the day before, game-day morning, inactives and close. On a Friday you
#    may want prices for Sunday right now. This pulls the main receptions line from every
#    book for every game that kicks off in the next --hours hours and has not started.
#    It uses the collector's own keys, budget record and folders (keep both files in the
#    same folder), and saves the snapshot as tier "manual". clean_odds.py picks it up, and
#    model_picks.py --upcoming always uses each prop's most recent snapshot.
#
#  COST: 1 credit per game (main line, one region). A full Sunday slate is about 13 credits.
#
#  RUN
#    .venv\Scripts\python.exe pull_odds_now.py              games in the next 72 hours
#    .venv\Scripts\python.exe pull_odds_now.py --hours 120  a wider window
#    .venv\Scripts\python.exe pull_odds_now.py --dry-run    show what it would pull and the cost
# =============================================================================

import argparse
import json
import time
from datetime import timedelta

import collect_live_odds as c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if c.LOCK_FILE.exists() and time.time() - c.LOCK_FILE.stat().st_mtime < 600:
        raise SystemExit("The scheduled collector is running right now; try again in a minute.")
    keys = c.load_keys()
    st = c.load_state()
    c.refresh_events(st, keys, force=True)            # free
    t = c.now_utc()
    games = sorted((c.parse_iso(e["commence_time"]), eid) for eid, e in st["events"].items()
                   if t + timedelta(minutes=2) < c.parse_iso(e["commence_time"]) < t + timedelta(hours=a.hours))
    cost_each = c.n_region_units("primary")
    left = c.total_credits(st, keys, t)
    print(f"{len(games)} games kick off in the next {a.hours:g} hours; about {len(games) * cost_each} credits "
          f"(~{left} left before this pull)")
    for ko, eid in games:
        ev = st["events"][eid]
        print(f"  {c.et(ko):%a %b %d %I:%M %p}  {ev['away_team']} @ {ev['home_team']}")
    if a.dry_run or not games:
        c.save_state(st)
        return
    params = {"markets": c.MAIN, "oddsFormat": "american", "dateFormat": "iso"}
    if c.PRIMARY_BOOKMAKERS.strip():
        params["bookmakers"] = c.PRIMARY_BOOKMAKERS.strip()
    else:
        params["regions"] = c.PRIMARY_REGIONS
    c.LOCK_FILE.write_text("pull_odds_now")
    try:
        n_ok = 0
        for ko, eid in games:
            ev = st["events"][eid]
            t = c.now_utc()
            try:
                data, cost = c.api_get(st, keys, f"/sports/{c.SPORT}/events/{eid}/odds", params, cost_hint=cost_each)
            except c.OutOfCredits:
                print("  out of credits on every key; stopping")
                break
            if data is None:
                continue
            books = data.get("bookmakers") or []
            mins = round((ko - t).total_seconds() / 60, 1)
            matchup = f"{ev['away_team']} @ {ev['home_team']}"
            c.log_pull([c.iso(t), "props", eid, matchup, ev["commence_time"], "manual", mins, len(books),
                        c.MAIN if books else "", cost, c.total_credits(st, keys, c.now_utc())])
            if not books:
                print(f"  {matchup:<46} no receptions props posted yet")
                continue
            data["_meta"] = {"tier": "manual", "pulled_at": c.iso(t), "minutes_before_kickoff": mins,
                             "params": dict(params)}
            (c.PROPS_DIR / f"{eid}__manual__{t.strftime('%Y%m%dT%H%M%SZ')}.json").write_text(json.dumps(data))
            print(f"  {matchup:<46} books={len(books)}  cost={cost}")
            n_ok += 1
        c.save_state(st)
        print(f"saved {n_ok} snapshots. Next: clean_odds.py, then model_picks.py --upcoming "
              f"(or just run_weekly.py --picks)")
    finally:
        c.LOCK_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
