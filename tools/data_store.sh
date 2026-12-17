#!/usr/bin/env bash
# The model's data folder lives outside git (it is several hundred MB). The workflow keeps it in
# GitHub's Actions cache between runs; this script is the fallback and the weekly backup:
#   tools/data_store.sh restore   if the cache came back empty: download the newest snapshot from the
#                                 release named data-snapshot (your first upload is data.zip; later the
#                                 weekly backups are data.tar.zst.part-*) and unpack it
#   tools/data_store.sh backup    pack data/ and upload it to that release (Tuesday runs), replacing
#                                 the previous backup
# Files that git tracks (picks ledger, game archive, schedule, overrides, odds) are always put back
# from git after a restore, because git always has their newest version.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=data-snapshot
TRACKED="data/picks/pick_ledger.json data/picks/game_archive data/picks/week_board.json data/picks/schedule_state.json data/reference odds_data"

case "${1:-}" in
  restore)
    if [ -f data/features/games.parquet ]; then
      echo "data/ came from the cache"
    else
      echo "no cached data/: downloading the snapshot from the $TAG release"
      rm -rf /tmp/snap && mkdir -p /tmp/snap
      if gh release download "$TAG" --dir /tmp/snap --pattern 'data.tar.zst.part-*' 2>/dev/null; then
        cat /tmp/snap/data.tar.zst.part-* | zstd -d | tar -x
      elif gh release download "$TAG" --dir /tmp/snap --pattern 'data*.zip' 2>/dev/null; then
        # your first upload: one or more zips (GitHub allows 2 GB per file). Each may hold data/ itself
        # or pieces of the inside of it (e.g. raw/ in one zip, everything else in another).
        # Zips made by Windows can mark folders read-only on Linux: make everything writable again.
        mkdir -p data
        for z in /tmp/snap/data*.zip; do
          echo "unpacking $(basename "$z")"
          u=$(mktemp -d)
          unzip -q -o "$z" -d "$u"
          chmod -R u+rwX "$u"
          if [ -d "$u/data" ]; then cp -a "$u/data/." data/; else cp -a "$u/." data/; fi
          rm -rf "$u"
        done
        chmod -R u+rwX data
      else
        echo "::error::No data snapshot found. Upload data.zip to a release tagged $TAG (see README)."
        exit 1
      fi
      rm -rf /tmp/snap
    fi
    git checkout HEAD -- $(for p in $TRACKED; do git ls-files --error-unmatch "$p" >/dev/null 2>&1 && echo "$p"; done) 2>/dev/null || true
    [ -f data/features/games.parquet ] || { echo "::error::data/ is incomplete after restore"; exit 1; }
    ;;
  backup)
    rm -rf /tmp/bk && mkdir -p /tmp/bk
    tar -c --exclude='data/site_cache' data | zstd -3 -T0 -q -o /tmp/bk/data.tar.zst
    split -b 1900m -d -a 2 /tmp/bk/data.tar.zst /tmp/bk/data.tar.zst.part-
    rm /tmp/bk/data.tar.zst
    for a in $(gh release view "$TAG" --json assets -q '.assets[].name' | grep '^data.tar.zst.part-' || true); do
      gh release delete-asset "$TAG" "$a" -y
    done
    gh release upload "$TAG" /tmp/bk/data.tar.zst.part-* --clobber
    echo "backup uploaded: $(du -ch /tmp/bk/data.tar.zst.part-* | tail -1 | cut -f1)"
    rm -rf /tmp/bk
    ;;
  *) echo "usage: $0 restore|backup"; exit 2 ;;
esac
