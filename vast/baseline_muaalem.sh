#!/usr/bin/env bash
# On the box: baseline accuracy before Muaalem training (docs/plan-muaalem.md). Runs in tmux "baseline";
# every step logs to runs/<step>.log, GPU use to runs/gpu.log, and runs/ syncs to the private HF repo
# under results/muaalem-baseline/ every 5 min (needs `hf auth login`, done by the user).
#   1. Muaalem eval sample: unseen reciters (5.0, 13.0) 12 row groups x every 4th = ~300 each;
#      the other 25 mushafs 4 x every 8th = ~50 each (range reads, no full download)
#   2. in parallel: base offline (whole clip) on Muaalem + EveryAyah test 300;
#      step 24,900 streaming at 300 ms and at 600 ms on Muaalem (EveryAyah 300 streaming is already known)
# Usage: vast/baseline_muaalem.sh            (attach: tmux attach -t baseline)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
HF_REPO=${HF_REPO:-Luxbg/quran-turbo-streaming-lora}
LORA=$ROOT/models/step24900.ckpt
OUT=$ROOT/prepared-muaalem-eval
DEC=(--look-back 8 --max-tokens 8)
GROUP_BY=(--group-by moshaf_id style reciter)

if [ -z "${TMUX:-}" ]; then
  mkdir -p runs
  tmux new-session -d -s baseline "bash $0 2>&1 | tee -a $ROOT/runs/baseline.log" 2>/dev/null || echo "already running"
  echo "baseline in tmux 'baseline'; log runs/baseline.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }

{ git rev-parse HEAD 2>/dev/null || echo "no git"; nvidia-smi; "$PY" -m pip freeze; } > runs/env.txt 2>&1
tmux new-session -d -s gpu "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 >> $ROOT/runs/gpu.log" 2>/dev/null || true
tmux new-session -d -s hfsync "while true; do $ROOT/.venv/bin/hf upload $HF_REPO $ROOT/runs results/muaalem-baseline --private --include '*.log' --include '*.json' --include '*.txt' --include '*.tsv' --commit-message 'baseline sync' >> $ROOT/runs/hf_sync.log 2>&1 && echo synced \$(date -u +%FT%TZ) >> $ROOT/runs/hf_sync.log; [ -f $ROOT/runs/BASELINE-DONE ] && exit 0; sleep 300; done" 2>/dev/null || true

log "prep: unseen reciters"
"$PY" -m quran.prepare_muaalem --out "$OUT" --fc-model-dir "$FC_DIR" --workers 16 --moshafs 5.0 13.0 --sample 12 4 2>&1 | tee runs/prep-unseen.log
log "prep: seen reciters"
SEEN=$("$PY" -c "from quran.prepare_muaalem import STYLE, UNSEEN_RECITERS; print(' '.join(m for m in STYLE if m not in ('5.0','13.0')))")
"$PY" -m quran.prepare_muaalem --out "$OUT" --fc-model-dir "$FC_DIR" --workers 16 --moshafs $SEEN --sample 4 8 2>&1 | tee runs/prep-seen.log
# seen-reciter segments land in train/validation by hash; for the baseline they are one eval set
"$PY" - <<'PYEOF'
import pandas as pd
o = "prepared-muaalem-eval"
pd.concat([pd.read_csv(f"{o}/{s}.tsv", sep="\t") for s in ("train", "validation")]).to_csv(f"{o}/seen.tsv", sep="\t", index=False)
for s in ("seen", "test_unseen"):
    d = pd.read_csv(f"{o}/{s}.tsv", sep="\t"); print(s, len(d), "segments", round(d.duration.sum() / 3600, 2), "h")
PYEOF
cp "$OUT"/*.tsv runs/ 2>/dev/null || true

E="$PY -m quran.eval_streaming --base $BASE_PT --device cuda --limit 0 --progress-every 50"
log "evals start (4 in parallel)"
$E --offline --tsv "$OUT/test_unseen.tsv" "${GROUP_BY[@]}" --out runs/offline-unseen.json > runs/offline-unseen.log 2>&1 &&
  $E --offline --tsv "$OUT/seen.tsv" "${GROUP_BY[@]}" --out runs/offline-seen.json > runs/offline-seen.log 2>&1 &&
  $E --offline --tsv "$PREPARED_DIR/test.tsv" --limit 300 --group-by reciter --out runs/offline-everyayah.json > runs/offline-everyayah.log 2>&1 &
P1=$!
$E --lora "$LORA" --chunk-ms 300 "${DEC[@]}" --tsv "$OUT/test_unseen.tsv" "${GROUP_BY[@]}" --out runs/s24900-300-unseen.json > runs/s24900-300-unseen.log 2>&1 &&
  $E --lora "$LORA" --chunk-ms 300 "${DEC[@]}" --tsv "$OUT/seen.tsv" "${GROUP_BY[@]}" --out runs/s24900-300-seen.json > runs/s24900-300-seen.log 2>&1 &
P2=$!
$E --lora "$LORA" --chunk-ms 600 "${DEC[@]}" --tsv "$OUT/test_unseen.tsv" "${GROUP_BY[@]}" --out runs/s24900-600-unseen.json > runs/s24900-600-unseen.log 2>&1 &&
  $E --lora "$LORA" --chunk-ms 600 "${DEC[@]}" --tsv "$OUT/seen.tsv" "${GROUP_BY[@]}" --out runs/s24900-600-seen.json > runs/s24900-600-seen.log 2>&1 &
P3=$!
FAIL=0
for p in $P1 $P2 $P3; do wait $p || FAIL=1; done
log "evals done (fail=$FAIL)"
touch runs/BASELINE-DONE
sleep 330  # let hfsync pick up the final files
log "finished"
