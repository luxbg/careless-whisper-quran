#!/usr/bin/env bash
# From the Mac: mirror the box's logs into ./runs-live every 30 s and follow them here.
# Usage: vast/watch.sh <ssh-port> <ssh-host>     (Ctrl-C stops watching; training keeps going)
set -uo pipefail
PORT=$1 HOST=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
DEST=$REPO/runs-live
mkdir -p "$DEST"
SSH="ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/vastai_quran} -o ConnectTimeout=15"

sync() {
  rsync -az -e "$SSH" --include='*/' --include='*.log' --include='*.csv' --include='*.json' --exclude='*' \
    root@"$HOST":/workspace/careless-whisper-quran/runs/ "$DEST"/ 2>/dev/null
  $SSH root@"$HOST" 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader' \
    > "$DEST/gpu.txt" 2>/dev/null
}

sync
touch "$DEST/train-pilot.log" "$DEST/train-full.log"
(while true; do sleep 30; sync; done) &
LOOP=$!
trap 'kill $LOOP 2>/dev/null' EXIT
echo "mirroring to $DEST (GPU: $(cat "$DEST/gpu.txt" 2>/dev/null))"
tail -F "$DEST"/train-*.log
