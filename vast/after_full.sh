#!/usr/bin/env bash
# On the box, after vast/full.sh: extra comparisons + a final full upload, so nothing depends on the Mac staying online.
# Waits for FULL_EXIT in runs/full.log. Usage: tmux new -d -s after "bash vast/after_full.sh 2>&1 | tee -a runs/after.log"
set -uo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
until grep -q "FULL_EXIT" runs/full.log; do sleep 60; done
echo "AFTER_START $(date -u)"
D=$(ls -d runs/ckpts/*_full_*)
cp "$D/steps_checkpoint/last.ckpt" runs/epoch_eval/final.ckpt
# streaming eval of step 22,800 (final + 17,400 already have one)
PYTHONUNBUFFERED=1 $PY -m quran.eval_streaming --base "$BASE_PT" --lora runs/epoch_eval/snap3.ckpt --tsv prepared/test.tsv \
  --out runs/grid/snap3_lb8_mt8.json --limit 300 --chunk-ms 300 600 --progress-every 100 --look-back 8 --max-tokens 8 2>&1 \
  | grep -E "clips|^\{|Traceback|Error"
echo "SNAP3_EVAL_DONE $(date -u)"
# standalone validation of the final checkpoint (bs 4, same clips as the trend), then bs 12 to test the batch-size gap
VAL_DUMP=runs/epoch_eval/dumppw_final.jsonl $PY training_code/train.py "${TRAIN_ARGS[@]}" --num_worker 8 --batch_size 4 \
  --limit_val_batches 450 --validate_ckpt runs/epoch_eval/final.ckpt 2>&1 | grep -E "VALIDATE|Traceback|Error" | sed "s/^/[final bs4] /"
for c in final snap3; do
  $PY training_code/train.py "${TRAIN_ARGS[@]}" --num_worker 8 --validate_ckpt runs/epoch_eval/$c.ckpt 2>&1 \
    | grep -E "VALIDATE|Traceback|Error" | sed "s/^/[$c bs12] /"
done
echo "VALIDATE_DONE $(date -u)"
"$ROOT/.venv/bin/hf" upload "$("$ROOT/.venv/bin/hf" auth whoami | sed -n 's/.*user: *//p' | head -1)/quran-turbo-streaming-lora" runs . \
  --private --include "*.ckpt" --include "*.csv" --include "*.log" --include "*.json" --include "*.jsonl" --include "*.yaml" --include "*.sh" \
  --commit-message "final upload $(date -u +%FT%TZ)" && echo "FINAL_UPLOAD_OK $(date -u)" || echo "FINAL_UPLOAD_FAILED $(date -u)"
echo "AFTER_DONE $(date -u)"
