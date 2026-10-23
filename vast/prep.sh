#!/usr/bin/env bash
# On the box: download + align EveryAyah. Resumable (finished shards are skipped).
# Usage: vast/prep.sh pilot|full
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
MODE=${1:?pilot or full}
WORKERS=${WORKERS:-$(( $(nproc) / 2 > 8 ? 8 : $(nproc) / 2 ))}  # each worker holds a ~1 GB ORT CUDA session
[ "$WORKERS" -lt 1 ] && WORKERS=1
TRAIN_EVERY=$([ "$MODE" = pilot ] && echo "$PILOT_EVERY" || echo 1)

run() { "$PY" -m quran.prepare_data --out "$PREPARED_DIR" --fc-model-dir "$FC_DIR" --device cuda --workers "$WORKERS" "$@"; }
run --split validation --every "$EVAL_EVERY"
run --split test --every "$EVAL_EVERY"
run --split train --every "$TRAIN_EVERY"
wc -l "$PREPARED_DIR"/*.tsv
du -sh "$PREPARED_DIR"
