# =============================================================================
#  NFL RECEPTIONS MODEL - THE WEEKLY AGENDA, AUTOMATED (GitHub Actions)
#
#  GitHub runs the workflow every 15 minutes. Each time, the odds collector runs first
#  (it takes the game-day morning snapshot and the others when due), then this script
#  decides whether a FULL RUN (run_weekly.py) is due. It follows the weekly agenda:
#
#    game-day morning   for every group of games sharing a morning moment (10 AM ET, or
#                       3 hours before kickoff if earlier, e.g. 6:30 AM for London), one
#                       run after the collector has that morning's odds - the official
#                       picks. If the collector has not got them 45 minutes after the
#                       morning moment, the run pulls odds itself (run_weekly.py --pull).
#                       A run must start at least 20 minutes before the group's first kickoff.
#    Tuesday 11 AM ET   last week's results; first projections for the new week
#    Friday 5 PM ET     the final injury report is out
#    an override file   edited on GitHub (data/reference/*.csv): a full run right away
#    by hand            "Run workflow" on the Actions tab (full, full with odds pull,
#                       re-price only, or newest odds for named teams)
#
#  Every task done is written to data/picks/schedule_state.json, so a late or repeated
#  tick never runs the same task twice.
#
#  USE (the workflow does this)
#    python scheduler.py plan     prints what to do and writes it for the workflow
#    python scheduler.py done ok  marks the planned tasks done ("failed" if the run failed: a failed
#                                 task is not retried on its own; GitHub emails you, and you can
#                                 start it again from the Actions tab)
#  Test with a pretend clock:  SCHED_NOW="2026-12-20 10:07" python scheduler.py plan
# =============================================================================

import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
UTC = timezone.utc
ODDS_STATE = HERE / "odds_data" / "live" / "state.json"
SCHED_STATE = HERE / "data" / "picks" / "schedule_state.json"
PLAN_FILE = HERE / ".plan.json"

MORNING_LAG = timedelta(minutes=5)        # start the official run this long after the morning moment ...
MORNING_GIVE_UP = timedelta(minutes=45)   # ... and pull odds itself if the collector has none by then
LAST_START = timedelta(minutes=20)        # never start a run later than this before the first kickoff
TUESDAY_HOUR, FRIDAY_HOUR = 11, 17


def now_et():
    s = os.environ.get("SCHED_NOW")
    if s:
        return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    return datetime.now(UTC).astimezone(ET)


def parse_iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def morning_time(ko):
    k = ko.astimezone(ET)
    return min(k.replace(hour=10, minute=0, second=0, microsecond=0), k - timedelta(hours=3))


def load(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def plan(now, event, task, teams):
    odds = load(ODDS_STATE, {"events": {}, "done": {}})
    done = load(SCHED_STATE, {"done": {}})["done"]
    keys, why, pull = [], [], False

    if event == "workflow_dispatch":
        mode = task if task in ("full", "full_pull", "picks", "latest_odds") else "full"
        teams = ",".join(t for t in re.split(r"[^A-Za-z0-9_]+", teams or "") if t).upper()   # letters only: it goes on a command line
        return {"run": True, "mode": mode, "pull": mode == "full_pull", "teams": teams, "keys": [],
                "why": [f"started by hand ({mode})"]}
    if event == "push":
        return {"run": True, "mode": "full", "pull": False, "teams": "", "keys": [],
                "why": ["an override file was edited"]}

    # ---- game-day mornings: one official run per morning moment
    groups = {}
    for eid, ev in odds.get("events", {}).items():
        ko = parse_iso(ev["commence_time"]).astimezone(ET)
        if now < ko < now + timedelta(hours=20):
            groups.setdefault(morning_time(ko), []).append((ko, eid))
    for m, games in sorted(groups.items()):
        key = f"official:{m:%Y-%m-%dT%H:%M}"
        first_ko = min(ko for ko, _ in games)
        if key in done or now < m + MORNING_LAG or now > first_ko - LAST_START:
            continue
        have = all("morning" in odds.get("done", {}).get(eid, {}) for _, eid in games)
        if have or now >= m + MORNING_GIVE_UP:
            keys.append(key)
            pull |= not have
            why.append(f"official game-day run for {len(games)} game(s), morning {m:%a %H:%M} ET"
                       + ("" if have else " (no collector snapshot yet: pulling odds)"))

    # ---- Tuesday and Friday runs
    for wd, hour, name in ((1, TUESDAY_HOUR, "tuesday"), (4, FRIDAY_HOUR, "friday")):
        key = f"{name}:{now:%Y-%m-%d}"
        if now.weekday() == wd and now.hour >= hour and key not in done:
            keys.append(key)
            why.append(f"{name} run")
    return {"run": bool(keys), "mode": "full", "pull": pull, "teams": "", "keys": keys,
            "why": why or ["nothing due"], "backup": any(k.startswith("tuesday:") for k in keys)}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan":
        now = now_et()
        event = os.environ.get("EVENT_NAME", "schedule")
        if event == "repository_dispatch":          # the cron-job.org tick: same as GitHub's own schedule
            event = "schedule"
        p = plan(now, event, os.environ.get("DISPATCH_TASK", ""),
                 os.environ.get("DISPATCH_TEAMS", ""))
        p["at"] = f"{now:%Y-%m-%d %H:%M} ET"
        PLAN_FILE.write_text(json.dumps(p))
        print(f"{p['at']}: " + "; ".join(p["why"]))
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"run={'true' if p['run'] else 'false'}\n")
                f.write(f"backup={'true' if p.get('backup') else 'false'}\n")
    elif cmd == "done":
        p = load(PLAN_FILE, {"keys": []})
        st = load(SCHED_STATE, {"done": {}})
        result = sys.argv[2] if len(sys.argv) > 2 else "ok"      # a failed run is not retried every 15 minutes:
        for k in p.get("keys", []):                              # start it again by hand from the Actions tab
            st["done"][k] = f"{now_et():%Y-%m-%d %H:%M} ET {result}"
        # keep the file short: forget tasks older than 60 days
        cutoff = f"{now_et() - timedelta(days=60):%Y-%m-%d}"
        st["done"] = {k: v for k, v in st["done"].items() if v[:10] >= cutoff}
        SCHED_STATE.parent.mkdir(parents=True, exist_ok=True)
        SCHED_STATE.write_text(json.dumps(st, indent=1, sort_keys=True))
        print(f"marked {result}: {', '.join(p.get('keys', [])) or 'nothing'}")
    elif cmd == "command":
        # the shell command for the planned run
        p = load(PLAN_FILE, {})
        mode = p.get("mode", "full")
        if mode == "picks":
            print("python run_weekly.py --picks")
        elif mode == "latest_odds":
            print(f"python run_weekly.py --pull && python make_board.py --latest-odds {p.get('teams') or 'NONE'}")
        else:
            print("python run_weekly.py" + (" --pull" if p.get("pull") else ""))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
