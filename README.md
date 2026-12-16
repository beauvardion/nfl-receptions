# NFL receptions model: automatic runs and website

GitHub runs the whole weekly agenda for you, and the results appear on a website you can open from any phone:

| When (ET) | What runs | Why |
|---|---|---|
| Every 15 minutes | Odds collector | Saves each game's 10 AM game-day odds, plus the early, day-before, inactives and close snapshots |
| Game-day mornings, just after 10 AM (6:30 AM for London games) | Full run | **Official picks**, priced at that morning's odds, exactly as the backtest was |
| Tuesday 11 AM | Full run | Last week's results; first projections for the new week; weekly backup of the data folder |
| Friday 5 PM | Full run | The final injury report is out |
| Whenever you edit a file in `data/reference/` | Full run | Your injury / QB news reaches the projections |

After every full run the website updates on its own: **This week, Picks, Live record, Spreads & totals, Game explorer, Results vs market**.
Games that have kicked off never change; only their results are added.

GitHub's scheduler can start a job a few minutes late. That is fine: the morning odds count anywhere from 9:00 to 10:15 AM (and 10:15 to 11:30 as a fallback), and the official run waits for them.

---

## One-time setup (about 30 minutes)

### 1. Put the new files into your Receptions folder
Unzip this package **into** `C:\Users\beauv\OneDrive\Desktop\Sports\NFL\Receptions` and let it **replace** `collect_live_odds.py` and `make_board.py`.
The new `collect_live_odds.py` has no keys in it. Your old one has your keys pasted in, and this repository will be public, so this step matters.

Check that no key is left in any script. In PowerShell, from the Receptions folder:
```
Select-String -Path *.py -Pattern "[0-9a-f]{32}"
```
It should print nothing except possibly `pull_nfl_receptions_odds.py`. That file is never uploaded: `.gitignore` leaves it out.

### 2. Record your exact package versions
```
.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
```
GitHub then installs the same versions your backtests used.

### 3. Stop the collector on your laptop
Open Task Scheduler, find the task that runs `run_collector.bat`, then right-click it and choose **Disable**.
Two collectors would spend your credits twice and disagree about what has been pulled.

### 4. Make the repository (GitHub Desktop)
1. Install GitHub Desktop (desktop.github.com) and sign in.
2. Go to **File → Add local repository**, choose the Receptions folder, and click **create a repository** when it offers. Name it `nfl-receptions` and leave the other settings alone.
3. The **Changes** list should show your scripts, `site/`, `tools/`, `.github/`, `scheduler.py`, `requirements*.txt`, plus a few data files: `data/picks/pick_ledger.json`, `data/picks/game_archive/...`, `data/picks/week_board.json`, `data/reference/*.csv`, `odds_data/live/...` and `odds_data/nfl_receptions_odds.csv`.
   It must **not** show `odds_api_keys.txt`, `.venv` or the big `data/raw`, `data/features` and similar folders.
4. Type "first upload", then **Commit to main**.
5. Click **Publish repository** and **untick "Keep this code private"**. GitHub's free plan only publishes websites from public repositories.

### 5. Add your Odds API keys as a secret
On github.com, open your repository and go to **Settings → Secrets and variables → Actions → New repository secret**.
- Name: `ODDS_API_KEYS`
- Secret: your two keys, **one per line** (key 1 first).

Secrets are encrypted. Nobody can read them, not even from the public repository, and the scripts never print them.

### 6. Turn on the website
Go to **Settings → Pages**, and under "Build and deployment" set **Source: GitHub Actions**.

### 7. Upload the data folder once
The model's data folder is too big for git, so GitHub gets one copy now and keeps it up to date itself.
1. In File Explorer, right-click the `data` folder in Receptions and choose **Send to → Compressed (zipped) folder**. Name the result `data.zip`.
   If it is over 2 GB, stop and ask Claude: GitHub's limit per file is 2 GB.
2. On github.com, open your repository and go to **Releases → Draft a new release**.
3. Click **Choose a tag**, type `data-snapshot`, and pick **Create new tag**. The title can be anything.
4. Drag `data.zip` into the box and click **Publish release**.

### 8. First run
Go to **Actions → Model → Run workflow**, choose task `full`, and click **Run workflow**.
The first run takes longer (about 20–40 minutes) because it unpacks `data.zip`.
When it is green, your site is at:

**`https://<your-github-username>.github.io/nfl-receptions/`**

Bookmark it on your phone.

---

## Day to day

**Nothing to run.** Open the website.

**Injury or QB news:** on github.com (the phone browser works), open `data/reference/player_overrides.csv` (or `qb_overrides.csv`). Tap the pencil, add the line the same way as before, and tap **Commit changes**.
A full run starts by itself, and the site updates about 15 minutes later.

**Run something by hand:** go to **Actions → Model → Run workflow** and pick a task:
- `full`: projections and picks (the normal full run)
- `full_pull`: the same, pulling current odds first
- `picks`: re-price only
- `latest_odds`: a full run, then the teams you type (for example `MIN`) priced at their newest odds instead of the morning lock. Those picks are marked provisional.

**If a run fails:** GitHub emails you. A failed task is not retried every 15 minutes on its own. Start it again with Run workflow.

**Looking back at a past week:** every game's pre-kickoff record is in `data/picks/game_archive/`, and the Live record page keeps every pick made before kickoff.

**Optional, exact start times:** GitHub's own scheduler can start a few minutes late. For exact times, a free service such as cron-job.org can start the workflow through GitHub's API at a set minute. It needs a GitHub access token stored on that site. The setup above already tolerates the usual delays, so this is not needed.

---

## How it works (files)

| File | What it does |
|---|---|
| `.github/workflows/model.yml` | The schedule. Runs the collector, asks `scheduler.py` what is due, restores the data folder, runs the model, builds and publishes the site, and commits the files that must never be lost |
| `scheduler.py` | The weekly agenda as code. Keeps `data/picks/schedule_state.json`, so no task runs twice |
| `collect_live_odds.py` | The odds collector. Keys come from the `ODDS_API_KEYS` secret |
| `tools/data_store.sh` | Restores `data/` from the Actions cache, or from the `data-snapshot` release; makes the weekly backup |
| `tools/build_site.py` + `tools/build_*_data.py` | Build the website and its history files |
| `tools/commit.sh` | Commits the ledger, archive, board, schedule, overrides and odds snapshots after each run |
| `site/` | The website: the same pages as the Claude simulator, reading the files the runs publish |

What lives where:
- **Git** (small, never lost): the pick ledger, game archive, board, schedule, your override files and every odds snapshot.
- **The Actions cache** (fast, between runs): the full `data/` folder.
- **The `data-snapshot` release** (weekly backup): the same folder, in case the cache is ever cleared.

Everything in this repository, its releases and the website is public. Only the API keys (secrets) are not.
