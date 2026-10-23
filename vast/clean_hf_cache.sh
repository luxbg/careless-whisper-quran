#!/usr/bin/env bash
# On the box: free the EveryAyah download cache (~111 GB) once prep is done; training reads only prepared/.
# Deletes the real blob behind every cached dataset file (the hub cache nests symlinks), then the repo dir.
# Usage: vast/clean_hf_cache.sh [--after-prep]   (--after-prep: wait for PREP_DONE in runs/full.log first)
set -uo pipefail
source "$(dirname "$0")/config.sh"
D=${HF_HOME:-$HOME/.cache/huggingface}/hub/datasets--tarteel-ai--everyayah
if [ "${1:-}" = "--after-prep" ]; then
  until grep -q "PREP_DONE" "$ROOT/runs/full.log" 2>/dev/null; do
    grep -q "FULL_EXIT" "$ROOT/runs/full.log" 2>/dev/null && { echo "full run exited before PREP_DONE, cache kept"; exit 1; }
    sleep 60
  done
fi
[ -d "$D" ] || { echo "no cache at $D"; exit 0; }
df -h / | tail -1
find "$D" -type l -print0 | xargs -0 -r readlink -f -z | sort -zu | xargs -0 -r rm -f
rm -rf "$D"
echo "HF_CACHE_CLEANED $(date -u)"; df -h / | tail -1
