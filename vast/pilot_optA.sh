#!/usr/bin/env bash
# On the box: option A pilot (docs/plan-muaalem.md). Runs in tmux "pilot"; every step logs to runs/<step>.log,
# GPU use to runs/gpu.log, and runs/ (logs, metrics, evals) syncs to the private HF repo under
# results/optA-pilot/ every 5 min (needs `hf auth login`, done by the user).
#   1. prep: EveryAyah already aligned from HF (val, test, EA_RECITERS train); Muaalem seen reciters 16 row groups x
#      every 2nd per mushaf (train/validation by hash) + unseen reciters (5.0, 13.0) same sample as the baseline
#   2. train from base: LoRA r128 attention + MLP, KL to the base model, MAX_STEPS steps; optimizer settings
#      as the base model's own LoRA (naazimsnh02 card): LR 5e-5, cosine, warmup 500, dropout 0.05, batch 24
#   3. eval final ckpt streaming 300 ms on unseen Muaalem + EveryAyah test 300 (same sets as the baseline)
# Usage: vast/pilot_optA.sh            (attach: tmux attach -t pilot)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
HF_REPO=${HF_REPO:-Luxbg/quran-turbo-streaming-lora}
MAX_STEPS=${MAX_STEPS:-1500}
# pilot EveryAyah slice: 6 whole reciters (~1 GB each) from the aligned HF dataset; downloads are billed per GB on Vast
EA_RECITERS=${EA_RECITERS:-"minshawi muhammad_jibreel nasser_alqatami saood_ash-shuraym yasser_ad-dussary muhsin_al_qasim"}
export PREPARED_MUAALEM_DIR=$ROOT/prepared-muaalem
DEC=(--look-back 8 --max-tokens 8)
GROUP_BY=(--group-by moshaf_id style reciter)

if [ -z "${TMUX:-}" ]; then
  mkdir -p runs
  tmux new-session -d -s pilot "GRAD_CKPT=${GRAD_CKPT:-1} MAX_STEPS=$MAX_STEPS bash $0 2>&1 | tee -a $ROOT/runs/pilot.log" 2>/dev/null || echo "already running"
  echo "pilot in tmux 'pilot'; log runs/pilot.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }

{ git rev-parse HEAD 2>/dev/null || echo "no git"; nvidia-smi; "$PY" -m pip freeze; } > runs/env.txt 2>&1
tmux new-session -d -s gpu "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 60 >> $ROOT/runs/gpu.log" 2>/dev/null || true
tmux new-session -d -s hfsync "while true; do $ROOT/.venv/bin/hf upload $HF_REPO $ROOT/runs results/optA-pilot --private --include '*.log' --include '*.json' --include '*.txt' --include '*.tsv' --include '*.csv' --commit-message 'optA pilot sync' >> $ROOT/runs/hf_sync.log 2>&1 && echo synced \$(date -u +%FT%TZ) >> $ROOT/runs/hf_sync.log; [ -f $ROOT/runs/PILOT-DONE ] && exit 0; sleep 300; done" 2>/dev/null || true

if [ ! -f runs/PREP-DONE ]; then
  [ -f "$PREPARED_DIR/train.tsv" ] && log "prep: EveryAyah already here" || {
  log "prep: EveryAyah from HF (already aligned; val, test, $EA_RECITERS)"
  mkdir -p "$PREPARED_DIR" && (cd "$PREPARED_DIR"
    "$ROOT/.venv/bin/hf" download Luxbg/quran-everyayah-aligned validation.tar test.tar meta/validation.tsv meta/test.tsv meta/train.tsv \
      $(for r in $EA_RECITERS; do echo train/$r.tar; done) --repo-type dataset --local-dir . 2>&1 | tail -2
    for t in validation.tar test.tar train/*.tar; do tar xf "$t" && rm "$t"; done
    cp meta/validation.tsv validation.tsv; cp meta/test.tsv test.tsv
    "$PY" -c "import pandas as pd, sys; d = pd.read_csv('meta/train.tsv', sep='\t'); d = d[d.reciter.isin(sys.argv[1:])]; d.to_csv('train.tsv', sep='\t', index=False); print('EA train', len(d))" $EA_RECITERS
    find train -name '*.flac' | wc -l) 2>&1 | tee runs/prep-everyayah.log; }
  # HF resets connections now and then; prepare_muaalem resumes from its finished per-file manifests
  muaalem() { for a in 1 2 3 4 5 6; do "$PY" -m quran.prepare_muaalem --out "$PREPARED_MUAALEM_DIR" --fc-model-dir "$FC_DIR" --workers 16 "$@" && return 0; log "prepare_muaalem attempt $a failed, retrying"; sleep 30; done; return 1; }
  log "prep: Muaalem unseen reciters"
  muaalem --moshafs 5.0 13.0 --sample 12 4 2>&1 | tee -a runs/prep-unseen.log
  log "prep: Muaalem seen reciters"
  SEEN=$("$PY" -c "from quran.prepare_muaalem import STYLE; print(' '.join(m for m in STYLE if m not in ('5.0','13.0')))")
  muaalem --moshafs $SEEN --sample 16 2 2>&1 | tee -a runs/prep-seen.log
  "$PY" - <<'PYEOF'
import os, pandas as pd
for d, splits in ((os.environ["PREPARED_DIR"], ("train", "validation", "test")),
                  (os.environ["PREPARED_MUAALEM_DIR"], ("train", "validation", "test_unseen"))):
    for s in splits:
        t = pd.read_csv(f"{d}/{s}.tsv", sep="\t"); print(d, s, len(t), "clips", round(t.duration.sum() / 3600, 1), "h")
PYEOF
  cp "$PREPARED_MUAALEM_DIR"/*.tsv runs/ 2>/dev/null || true
  touch runs/PREP-DONE
fi

# GRAD_CKPT=0 drops --grad_checkpointing from config.sh's TRAIN_ARGS (faster when the card has the memory, e.g. 40 GB)
ARGS=(); for a in "${TRAIN_ARGS[@]}"; do [ "${GRAD_CKPT:-1}" = 0 ] && [ "$a" = --grad_checkpointing ] && continue; ARGS+=("$a"); done
log "train: r128 + mlp128, kd 1, batch 24, LR 5e-5, $MAX_STEPS steps, grad checkpointing ${GRAD_CKPT:-1}"
for attempt in 1 2 3; do
  if "$PY" training_code/train.py "${ARGS[@]}" --name optA-pilot --epochs 1 \
      --dataset EVERYAYAH-ALIGNED MUAALEM-ALIGNED --rank 128 --mlp_rank 128 --distill_weight 1 \
      --batch_size 24 --learning_rate 5e-5 --lora_dropout 0.05 \
      --lr_schedule cosine --warmup_steps 500 --max_steps "$MAX_STEPS" --bucket_batches \
      --ckpt_every_n_steps 500 --val_check_interval 500 --limit_val_batches 50 --top_k 1 2>&1 | tee -a runs/train.log; then
    break
  fi
  log "train attempt $attempt failed"; sleep 30
done
find runs -name metrics.csv -exec cp {} runs/metrics.csv \; 2>/dev/null || true
CKPT=$(ls -t $(find runs -path '*steps_checkpoint*' -name 'steps-checkpoint-step=*.ckpt') | head -1)
log "eval: $CKPT"

E="$PY -m quran.eval_streaming --base $BASE_PT --device cuda --limit 0 --progress-every 50 --lora $CKPT --chunk-ms 300"
$E "${DEC[@]}" --tsv "$PREPARED_MUAALEM_DIR/test_unseen.tsv" "${GROUP_BY[@]}" --out runs/optA-300-unseen.json > runs/optA-300-unseen.log 2>&1 &
P1=$!
$E "${DEC[@]}" --tsv "$PREPARED_DIR/test.tsv" --limit 300 --group-by reciter --out runs/optA-300-everyayah.json > runs/optA-300-everyayah.log 2>&1 &
P2=$!
FAIL=0
for p in $P1 $P2; do wait $p || FAIL=1; done
"$PY" - "$CKPT" <<'PYEOF' > runs/export-check.log 2>&1 || FAIL=1
import sys, torch
from pathlib import Path
from quran.streaming_io import load_trained, merged_state_dict
sd = torch.load("models/quran-turbo.pt", map_location="cpu", weights_only=False)
sd = sd.get("model_state_dict", sd.get("state_dict"))
ms = merged_state_dict(load_trained(Path("models/quran-turbo.pt"), Path(sys.argv[1])))
print("merged == base layout:", set(ms) == set(sd))
PYEOF
log "pilot done (fail=$FAIL)"
touch runs/PILOT-DONE
