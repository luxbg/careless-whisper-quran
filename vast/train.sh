#!/usr/bin/env bash
# On the box: train until done, restarting from last.ckpt after any crash.
# Runs inside tmux session "train" so it survives SSH disconnects; also used by onstart.sh.
# Usage: vast/train.sh pilot|full        (attach: tmux attach -t train)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
MODE=${1:?pilot or full}
EPOCHS=$([ "$MODE" = pilot ] && echo 1 || echo 2)

if [ -z "${TMUX:-}" ] && [ "${NO_TMUX:-0}" != 1 ]; then
  tmux new-session -d -s train "bash $0 $MODE 2>&1 | tee -a $ROOT/runs/train-$MODE.log" 2>/dev/null \
    || echo "tmux session 'train' already running"
  echo "training in tmux session 'train'; log: $ROOT/runs/train-$MODE.log"
  exit 0
fi
mkdir -p "$ROOT/runs"
echo "$MODE" > "$ROOT/runs/MODE"
for attempt in $(seq 1 20); do
  echo "=== attempt $attempt $(date -u)"
  if "$PY" training_code/train.py "${TRAIN_ARGS[@]}" --name "$MODE" --epochs "$EPOCHS"; then
    echo "=== training finished $(date -u)"; touch "$ROOT/runs/DONE-$MODE"; exit 0
  fi
  sleep 30
done
echo "=== gave up after 20 attempts"; exit 1
