#!/usr/bin/env bash
# From the Mac: fetch checkpoints (LoRA-only, ~80 MB each), logs and eval reports.
# Usage: vast/pull.sh <ssh-port> <ssh-host>
set -euo pipefail
PORT=$1 HOST=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
rsync -az -e "ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/vastai_quran}" root@"$HOST":/workspace/careless-whisper-quran/runs/ "$REPO"/runs/
