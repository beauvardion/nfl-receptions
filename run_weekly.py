# =============================================================================
#  NFL RECEPTIONS MODEL - RUN EVERYTHING IN ORDER
#
#  WHAT IT DOES
#    Runs each step of the pipeline with the project's Python, in the right order, stops at
#    the first error, and prints how long each step took. Every step only reads what the
#    step before it wrote, so order matters:
#
#      1 nfl_data_ingest.py            new results, injury reports, depth charts, rosters
#        apply_overrides.py            your late injury news (data/reference/player_overrides.csv)
#      2 build_features.py             pregame features (incl. the projected starting QB)
#      3 model_game_sim.py --upcoming  plays / game script for games not yet played
#      4 model_pass_volume.py --upcoming   dropbacks and team targets
#      5 model_target_share.py --upcoming  each player's targets
#      6 model_receptions.py --upcoming    each player's receptions
#        model_team_strength.py            the model's OWN spread and total (Phase 9; simulator only)
#        model_game_sim.py --targets model simulations scaled to those own lines (Spreads & totals page)
#      7 pull_odds_now.py              (only with --pull) current prices for upcoming games
#      8 clean_odds.py                 every odds snapshot -> clean tables
#      9 model_picks.py --upcoming     blend with the market, price every book
#     10 make_board.py                 this week's board for the simulator: every game of the
#                                      week (played ones too), every forecast, every prop, and
#                                      the rule-7 best bets
#
#  RUN (from the project folder)
#    .venv\Scripts\python.exe run_weekly.py            steps 1-6, 8-10 (after games finish, e.g. Tuesday)
#    .venv\Scripts\python.exe run_weekly.py --pull     same, and pull current odds first (step 7)
#    .venv\Scripts\python.exe run_weekly.py --picks    only steps 8-10: re-price with the newest odds
#    .venv\Scripts\python.exe run_weekly.py --picks --pull   pull odds now, then re-price
#    .venv\Scripts\python.exe run_weekly.py --history  full rebuild of every season (after code
#                                                      changes; slow: about 1.5 hours)
#
#  A NORMAL WEEK
#    Tuesday/Wednesday: run_weekly.py  (new results + new forecasts; ingest again on Friday
#                       for the final injury report: run_weekly.py again)
#    Friday-Sunday:     the scheduled collector keeps grabbing odds; whenever you want
#                       picks: run_weekly.py --picks   (add --pull for prices right now)
#    Sunday morning:    run_weekly.py --picks  (after the 10 AM snapshot; inactives come
#                       90 minutes before kickoff - re-run after them if you can)
#    Then load data/picks/week_board.json on the simulator's "This week" or "Picks" page.
#
#  LATE INJURY NEWS (a reporter says a player is out before the official report has it)
#    1. add him to data/reference/player_overrides.csv   e.g.  ,,SF,Brock Purdy,Out,
#    2. .venv\Scripts\python.exe run_weekly.py --pull    (a full run: --picks alone does NOT
#       redo the forecasts, so his teammates' projections would not change)
# =============================================================================

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def step(name, args):
    t0 = time.time()
    print(f"\n{'=' * 78}\n>> {name} {' '.join(args)}\n{'=' * 78}", flush=True)
    r = subprocess.run([PY, str(HERE / name)] + args, cwd=HERE)
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"\n!! {name} failed (exit {r.returncode}) after {dt:.0f}s. Fix the error above and re-run.")
        sys.exit(r.returncode)
    print(f"-- {name} done in {dt / 60:.1f} min")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", action="store_true", help="only re-clean the odds and re-price (fast)")
    ap.add_argument("--pull", action="store_true", help="pull current odds for upcoming games first")
    ap.add_argument("--history", action="store_true", help="rebuild every season (slow)")
    ap.add_argument("--hours", default="72", help="with --pull: games kicking off within this many hours")
    a = ap.parse_args()
    t0 = time.time()
    up = [] if a.history else ["--upcoming"]
    if not a.picks:
        step("nfl_data_ingest.py", [])
        step("apply_overrides.py", [])
        step("build_features.py", ["--skip-cv"] if not a.history else [])
        step("model_game_sim.py", up)
        step("model_pass_volume.py", up)
        step("model_target_share.py", up)
        step("model_receptions.py", up)
        step("model_team_strength.py", up)
        step("model_game_sim.py", ["--targets", "model"] + up)
    else:
        ov, rec = HERE / "data/reference/player_overrides.csv", HERE / "data/receptions/player_receptions.parquet"
        if ov.exists() and rec.exists() and ov.stat().st_mtime > rec.stat().st_mtime:
            print("!! player_overrides.csv changed after the last forecast run. --picks does not redo the forecasts:\n"
                  "   run  run_weekly.py --pull  (without --picks) for the injury news to reach the projections.")
    if a.pull:
        step("pull_odds_now.py", ["--hours", a.hours])
    step("clean_odds.py", [])
    step("model_picks.py", [] if a.history else ["--upcoming"])
    step("make_board.py", [])
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. "
          f"Load data/picks/week_board.json on the simulator's This week / Picks pages.")


if __name__ == "__main__":
    main()
