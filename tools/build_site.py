"""Builds the website in _site/ after a run: the page (site/), this week's board, and the history
datasets for the Spreads & totals, Game explorer and Results vs market pages.

Each history dataset is rebuilt from the model outputs; if one fails, the last good copy (kept in
data/site_cache/) is used, so one broken builder never takes the site down."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE, OUT, CACHE = ROOT / "site", ROOT / "_site", ROOT / "data" / "site_cache"
BUILDERS = {
    "build_explorer_data.py": ["explorer_games.json", "explorer_team_games.json", "explorer_players.json", "explorer_calibration.json"],
    "build_results_data.py": ["explorer_props.json"],
    "build_markets_data.py": ["explorer_markets.json"],
}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SITE, OUT)
    (OUT / "data").mkdir(exist_ok=True)
    (OUT / ".nojekyll").write_text("")
    board = ROOT / "data" / "picks" / "week_board.json"
    if board.exists():
        shutil.copy2(board, OUT / "data" / "week_board.json")
    else:
        print("!! no data/picks/week_board.json yet")
    CACHE.mkdir(parents=True, exist_ok=True)
    failed = []
    for script, files in BUILDERS.items():
        r = subprocess.run([sys.executable, str(ROOT / "tools" / script)], cwd=ROOT)
        for f in files:
            built = OUT / "data" / f
            if r.returncode == 0 and built.exists():
                shutil.copy2(built, CACHE / f)
            elif (CACHE / f).exists():
                shutil.copy2(CACHE / f, built)
                failed.append(f"{f} (used the last good copy)")
            else:
                failed.append(f"{f} (missing)")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"site built in _site/: {size:.1f} MB" + (f"; problems: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
