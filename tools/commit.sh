#!/usr/bin/env bash
# Commits the files git keeps (odds snapshots, pick ledger, game archive, board, schedule) and pushes.
# .gitignore decides what can be added, so data/ itself never goes into git.
set -uo pipefail
cd "$(dirname "$0")/.."
git config user.name "model-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
for p in odds_data data/picks data/reference; do [ -e "$p" ] && git add -A -- "$p"; done
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "$1"
# If someone else saved the same files meanwhile (another run, or an edit on github.com), this run's
# version wins ("-X theirs" while rebasing means: keep the commit being replayed, i.e. ours). A failed
# attempt is undone before the next try, so it can never get stuck half-way.
for i in 1 2 3 4 5; do
  if git pull -q --rebase -X theirs && git push -q; then echo "pushed: $1"; exit 0; fi
  git rebase --abort 2>/dev/null || true
  sleep $((i * 5))
done
echo "::error::could not push after 5 tries"; exit 1
