#!/usr/bin/env bash
# From the Mac: copy this repo + the gated FastConformer model to a Vast box.
# Usage: vast/push.sh <ssh-port> <ssh-host>     (from the instance's "Connect" command, e.g. 41234 ssh5.vast.ai)
set -euo pipefail
PORT=$1 HOST=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
FC_SRC=${FC_SRC:-$HOME/Work/tarteel/onnx-fastconformer-quran}
SSH="ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/vastai_quran} -o StrictHostKeyChecking=accept-new"
$SSH root@"$HOST" "mkdir -p /workspace/careless-whisper-quran/fc"
rsync -az -e "$SSH" --exclude .venv --exclude .venv-tools --exclude models --exclude 'prepared*' \
  --exclude 'runs*' --exclude __pycache__ --exclude hf_work --exclude whisper.cpp --exclude mac_test --exclude ckpt_ep2 --exclude /data "$REPO"/ root@"$HOST":/workspace/careless-whisper-quran/
[ -n "${NO_FC:-}" ] || rsync -az -e "$SSH" "$FC_SRC"/model.onnx "$FC_SRC"/tokens.txt "$FC_SRC"/tokenizer.model \
  root@"$HOST":/workspace/careless-whisper-quran/fc/
echo "pushed. next on the box: bash /workspace/careless-whisper-quran/vast/setup.sh"
