#!/usr/bin/env bash
# Commits the files git keeps (odds snapshots, pick ledger, game archive, board, schedule) and pushes.
# .gitignore decides what can be added, so data/ itself never goes into git.
set -uo pipefail
cd "$(dirname "$0")/.."
git config user.name "model-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A -- odds_data data/picks data/reference 2>/dev/null
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "$1"
for i in 1 2 3 4 5; do
  git pull -q --rebase && git push -q && { echo "pushed: $1"; exit 0; }
  sleep $((i * 5))
done
echo "::error::could not push after 5 tries"; exit 1
