#!/usr/bin/env bash
# On the box: untrained baseline vs latest checkpoint on the test subset, 3 chunk sizes.
# Usage: vast/eval.sh pilot|full [clips=300]
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
MODE=${1:?pilot or full}; N=${2:-300}
CKPT=$(ls -t "$ROOT"/runs/ckpts/*_"$MODE"_*/steps_checkpoint/last.ckpt | head -1)
echo "checkpoint: $CKPT"
"$PY" -m quran.eval_streaming --base "$BASE_PT" --lora "$CKPT" --tsv "$PREPARED_DIR/test.tsv" --limit "$N" \
  --chunk-ms 300 600 1000 --out "$ROOT/runs/eval-$MODE.json"
"$PY" -m quran.eval_streaming --base "$BASE_PT" --tsv "$PREPARED_DIR/test.tsv" --limit 50 \
  --chunk-ms 300 --out "$ROOT/runs/eval-baseline.json"
