#!/usr/bin/env bash
# On the box: full run after the pilot. Re-preps train with every clip (pilot shard manifests
# would otherwise be skipped as done; val/test subsets are reused), trains 2 epochs, evaluates,
# syncs to HF. Runs in tmux session "full".   Usage: vast/full.sh [wait-for-tmux-session]
set -uo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
if [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s full "bash $0 ${1:-} 2>&1 | tee -a $ROOT/runs/full.log"; echo "started tmux session full"; exit 0
fi
[ -n "${1:-}" ] && while tmux has-session -t "$1" 2>/dev/null; do sleep 30; done  # let a running eval finish first
echo "FULL_START $(date -u)"
echo full > runs/MODE
rm -f "$PREPARED_DIR"/train/manifest-*.tsv "$PREPARED_DIR"/train.tsv
bash vast/prep.sh full && echo "PREP_DONE $(date -u)" || { echo "FULL_EXIT prep failed $(date -u)"; exit 1; }
bash vast/clean_hf_cache.sh
env -u TMUX bash vast/hf_sync.sh  # own tmux session; inside tmux it would loop in the foreground and block
NO_TMUX=1 bash vast/train.sh full && echo "TRAIN_DONE $(date -u)" || { echo "FULL_EXIT train failed $(date -u)"; exit 1; }
PYTHONUNBUFFERED=1 bash vast/eval.sh full && echo "EVAL_DONE $(date -u)"
echo "FULL_EXIT $? $(date -u)"
