#!/bin/bash
# decode-settings grid on the pilot checkpoint, 100 test clips, 300 + 600 ms
cd /workspace/careless-whisper-quran && source vast/config.sh
CK=$(ls -t runs/ckpts/*_pilot_*/steps_checkpoint/last.ckpt | head -1)
run() { name=$1; shift; PYTHONUNBUFFERED=1 $PY -m quran.eval_streaming --base "$BASE_PT" --lora "$CK" --tsv prepared/test.tsv \
  --limit 100 --chunk-ms 300 600 --progress-every 50 --out runs/grid/$name.json "$@" 2>&1 | grep -E "clips|^\{|Traceback|Error" | sed "s/^/[$name] /"; }
mkdir -p runs/grid
( run lb2 --look-back 2; run lb8 --look-back 8; run lb4_mt8 --look-back 4 --max-tokens 8 ) &
( run lb4 --look-back 4; run lb4_nr12 --look-back 4 --no-repeat 12; run lb8_mt8 --look-back 8 --max-tokens 8 ) &
wait
echo GRID_DONE
