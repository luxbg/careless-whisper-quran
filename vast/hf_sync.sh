#!/usr/bin/env bash
# On the box: every 10 min, upload runs/ to a PRIVATE Hugging Face model repo:
# last.ckpt + the 2 newest step checkpoints (LoRA-only, ~80 MB each), best-val checkpoints,
# CSV logs, train/pilot logs, eval JSON. Step checkpoints rotated out locally are deleted
# remotely too, so the repo stays small. Needs `hf auth login` (done by you, write token).
# Usage: vast/hf_sync.sh [repo]      (runs in tmux session "hfsync"; stop: tmux kill-session -t hfsync)
set -uo pipefail
source "$(dirname "$0")/config.sh"
REPO=${1:-$("$ROOT/.venv/bin/hf" auth whoami 2>/dev/null | sed -n 's/.*user: *//p' | head -1)/quran-turbo-streaming-lora}
HF=$ROOT/.venv/bin/hf
if [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s hfsync "bash $0 $REPO 2>&1 | tee -a $ROOT/runs/hf_sync.log" 2>/dev/null || echo "hfsync already running"
  echo "syncing $ROOT/runs -> $REPO (private) every 10 min; log runs/hf_sync.log"
  exit 0
fi
while true; do
  [ -d "$ROOT/runs" ] && "$HF" upload "$REPO" "$ROOT/runs" . --private --format quiet \
    --include "*.ckpt" --include "*.csv" --include "*.log" --include "*.json" --include "*.yaml" \
    --exclude "prepared*" --delete "ckpts/*/steps_checkpoint/steps-checkpoint-*.ckpt" \
    --commit-message "sync $(date -u +%FT%TZ)" && echo "synced $(date -u +%FT%TZ)" || echo "sync failed $(date -u +%FT%TZ)"
  [ -f "$ROOT/runs/DONE-$(cat "$ROOT/runs/MODE" 2>/dev/null)" ] && [ -f "$ROOT/runs/eval-$(cat "$ROOT/runs/MODE")".json ] && { echo "run finished, final sync done"; exit 0; }
  sleep 600
done
