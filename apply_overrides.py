# =============================================================================
#  NFL RECEPTIONS MODEL - YOUR LATE INJURY NEWS (player status overrides)
#
#  WHAT IT DOES
#    The model takes each player's game status (Out / Doubtful / Questionable) from the
#    official injury report. When news breaks before the report has it (a reporter says a
#    player is out), list him in data/reference/player_overrides.csv and this script writes
#    your status into the injury report the model reads. Everything downstream then uses it:
#      - an Out or Doubtful QB is skipped when picking the projected starter (the next QB on
#        the depth chart starts in the simulations)
#      - an Out player gets 0% chance to play, and his targets go to his teammates
#      - his props get no pick on the board (bets on a player who sits are void anyway)
#
#  THE FILE  data/reference/player_overrides.csv   (made empty the first time this runs)
#      season,week,team,player,status,note
#      ,,SF,Brock Purdy,Out,reporter
#      ,,JAX,Parker Washington,Out,
#    season / week  leave blank for the current week (the next week with unplayed games)
#    team           the player's team (NFL abbreviation: SF, JAX, LA, ...)
#    player         his name as nflverse writes it, or his gsis id (00-00xxxxx)
#    status         Out, Doubtful, Questionable, or Active (clears an official designation,
#                   e.g. a Questionable player you know will play)
#    note           anything; ignored
#  Rows for past weeks are ignored, so old rows can stay, but it is tidier to clear the file
#  each week.
#
#  RUN  run_weekly.py runs this right after the data download. To use new news:
#    .venv\Scripts\python.exe run_weekly.py --pull      (full forecast + current odds)
#  On its own (then run the rest of the pipeline):
#    .venv\Scripts\python.exe apply_overrides.py
#
#  HOW IT KEEPS THE DOWNLOAD SAFE
#    The first time it sees a freshly downloaded injury file it keeps an untouched copy in
#    data/reference/_injuries_downloaded/. Each run starts from that copy, so removing a row
#    from your CSV really removes the override.
# =============================================================================

import shutil
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
INJ = NFLV / "injuries"
REF = HERE / "data" / "reference"
CSV = REF / "player_overrides.csv"
KEEP = REF / "_injuries_downloaded"
STATUSES = {"out": "Out", "doubtful": "Doubtful", "questionable": "Questionable", "active": None}
TEAM_FIX = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def current_week():
    s = pl.read_parquet(NFLV / "schedules" / "schedules.parquet").filter(pl.col("result").is_null())
    if not s.height:
        return None
    r = s.sort("gameday", "season", "week").row(0, named=True)
    return int(r["season"]), int(r["week"])


def main():
    REF.mkdir(parents=True, exist_ok=True)
    if not CSV.exists():
        CSV.write_text("season,week,team,player,status,note\n", encoding="utf-8")
        print(f"made an empty {CSV.relative_to(HERE)}: add players there when news breaks")
    ov = pl.read_csv(CSV, infer_schema_length=0, truncate_ragged_lines=True).filter(
        pl.col("player").is_not_null() & (pl.col("player").str.strip_chars() != ""))
    cw = current_week()
    players = pl.read_parquet(NFLV / "players" / "players.parquet")
    rows, problems = [], []
    for r in ov.iter_rows(named=True):
        season = int(r["season"]) if (r.get("season") or "").strip() else (cw[0] if cw else None)
        week = int(r["week"]) if (r.get("week") or "").strip() else (cw[1] if cw else None)
        team = TEAM_FIX.get((r.get("team") or "").strip().upper(), (r.get("team") or "").strip().upper())
        who = (r["player"] or "").strip()
        st = (r.get("status") or "").strip().lower()
        if season is None or week is None:
            problems.append(f"{who}: no current week found; fill in season and week"); continue
        if cw and (season, week) < cw:
            continue                                   # an old row: that week is over
        if st not in STATUSES:
            problems.append(f"{who}: status '{r.get('status')}' (use Out, Doubtful, Questionable or Active)"); continue
        if who.startswith("00-"):
            m = players.filter(pl.col("gsis_id") == who)
        else:
            m = players.filter(pl.col("display_name").str.to_lowercase() == who.lower())
            if m.height > 1 and team:
                m = m.filter(pl.col("latest_team") == team)
            if m.height == 0:                          # e.g. "Michael Pittman" vs "Michael Pittman Jr."
                m = players.filter(pl.col("display_name").str.to_lowercase().str.starts_with(who.lower())
                                   & (pl.col("latest_team") == team))
        if m.height != 1:
            problems.append(f"{who} ({team}): {'not found' if m.height == 0 else f'{m.height} players match'}; "
                            f"use his gsis id instead"); continue
        p = m.row(0, named=True)
        team = team or p["latest_team"]
        rows.append({"season": season, "week": week, "team": team, "gsis_id": p["gsis_id"],
                     "position": p.get("position"), "full_name": p["display_name"],
                     "first_name": p.get("first_name"), "last_name": p.get("last_name"),
                     "report_status": STATUSES[st], "season_type": "REG", "game_type": "REG"})
        print(f"  {p['display_name']:24s} {p.get('position') or '':3s} {team:4s} {season} wk {week}: "
              f"{STATUSES[st] or 'Active (designation cleared)'}")
    for s in sorted({r["season"] for r in rows} | ({cw[0]} if cw else set())):
        live = INJ / f"injuries_{s}.parquet"
        keep = KEEP / f"injuries_{s}.parquet"
        if not live.exists():
            continue
        KEEP.mkdir(parents=True, exist_ok=True)
        # a fresh download is newer than the kept copy: keep it untouched before changing anything
        if not keep.exists() or live.stat().st_mtime > keep.stat().st_mtime + 1:
            shutil.copy2(live, keep)
        base = pl.read_parquet(keep)
        mine = [r for r in rows if r["season"] == s]
        if mine:
            o = pl.DataFrame(mine)
            o = o.with_columns([pl.col(c).cast(base.schema[c]) for c in o.columns if c in base.columns])
            key = o.select("week", "gsis_id")
            base = pl.concat([base.join(key, on=["week", "gsis_id"], how="anti"),
                              o.select([c for c in o.columns if c in base.columns])], how="diagonal_relaxed")
        tmp = live.with_suffix(".tmp")
        base.write_parquet(tmp)
        tmp.replace(live)
        shutil.copystat(keep, live)                    # same time stamp as the kept copy: not "fresh"
    print(f"player overrides: {len(rows)} applied" + (f", {len(problems)} skipped:" if problems else ""))
    for m in problems:
        print("  !! " + m)
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
