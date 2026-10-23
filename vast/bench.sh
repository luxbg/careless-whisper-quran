#!/usr/bin/env bash
# On the box: prep 2 train shards + time 60 training steps, project the pilot and full runs.
# Usage: USD_PER_HOUR=0.34 vast/bench.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
BENCH_DIR=$ROOT/prepared-bench
WORKERS=${WORKERS:-$(( $(nproc) / 2 > 8 ? 8 : $(nproc) / 2 ))}  # each worker holds a ~1 GB ORT CUDA session

# Alignment speed too: time two shards (~3k clips).
start=$(date +%s)
"$PY" -m quran.prepare_data --split train --shards 2 --out "$BENCH_DIR" --fc-model-dir "$FC_DIR" --device cuda --workers "$WORKERS"
"$PY" -m quran.prepare_data --split validation --shards 1 --limit 200 --out "$BENCH_DIR" --fc-model-dir "$FC_DIR" --device cuda --workers 1
echo "PREP $(( $(date +%s) - start )) s for $(($(wc -l < "$BENCH_DIR/train.tsv") - 1)) train clips (incl. 2 shard downloads)"

# pilot = 1 epoch on ~24k clips, full = 2 epochs on 167.8k: projections below are per epoch count given
for spec in "1 24000" "2 167800"; do
  set -- $spec
  BENCH_PROJECT_CLIPS=$2 PREPARED_DIR=$BENCH_DIR "$PY" training_code/train.py "${TRAIN_ARGS[@]}" --name bench --epochs "$1" \
    --benchmark 60 --usd_per_hour "${USD_PER_HOUR:-0}" > "$ROOT/runs/bench-train-$1ep.log" 2>&1 \
    || { echo "training benchmark failed:"; grep -E "Error|Traceback" "$ROOT/runs/bench-train-$1ep.log" | tail -5; }
  grep BENCHMARK "$ROOT/runs/bench-train-$1ep.log"
done
