#!/usr/bin/env bash
# On the box: option A full run (docs/plan-muaalem.md), after the pilot (vast/pilot_optA.sh).
#   vast/full_optA.sh prep    all EveryAyah train reciters (aligned tars from HF) + all of Muaalem, into separate dirs
#                             (prepared-full/ TSVs pointing at prepared/ audio; prepared-muaalem-full/), so a running
#                             pilot is untouched. CPU only (FastConformer on 48 workers); safe next to GPU training.
#   vast/full_optA.sh train   LoRA r128 + MLP 128, distillation, base-model optimizer settings, up to 3 epochs with early
#                             stop on val WER (EveryAyah + Muaalem validation), resumes from last.ckpt after a crash.
# Each runs in its own tmux session (fullprep / full); logs in runs/, synced to HF results/optA-full/ (+ checkpoints
# every hour under optA-full/ckpts/).
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
MODE=${1:?prep or train}
HF_REPO=${HF_REPO:-Luxbg/quran-turbo-streaming-lora}
LR=${LR:-5e-5}
FULL_EA=$ROOT/prepared-full
FULL_MUA=$ROOT/prepared-muaalem-full

if [ -z "${TMUX:-}" ]; then
  mkdir -p runs
  S=$([ "$MODE" = prep ] && echo fullprep || echo full)
  tmux new-session -d -s "$S" "LR=$LR bash $0 $MODE 2>&1 | tee -a $ROOT/runs/full-$MODE.log" 2>/dev/null || echo "already running"
  echo "$MODE in tmux '$S'; log runs/full-$MODE.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }

if [ "$MODE" = prep ]; then
  log "full prep: EveryAyah all train reciters"
  mkdir -p "$FULL_EA"
  (cd "$PREPARED_DIR"
    need=$("$PY" -c "import os, pandas as pd; have = set(os.listdir('train/audio')) if os.path.isdir('train/audio') else set()
print(' '.join(f'train/{r}.tar' for r in sorted(pd.read_csv('meta/train.tsv', sep='\t').reciter.unique()) if r not in have))")
    # empty $need would make hf download the whole dataset
    [ -n "$need" ] && for a in 1 2 3 4 5; do "$ROOT/.venv/bin/hf" download Luxbg/quran-everyayah-aligned $need --repo-type dataset --local-dir . 2>&1 | tail -1 && break; sleep 30; done
    for t in train/*.tar; do [ -f "$t" ] && tar xf "$t" && rm "$t"; done
    cp meta/train.tsv "$FULL_EA/train.tsv"; cp meta/validation.tsv "$FULL_EA/validation.tsv"; cp meta/test.tsv "$FULL_EA/test.tsv"
    echo "EveryAyah flac files: $(find train/audio -name '*.flac' | wc -l)")
  log "full prep: Muaalem all mushafs (48 CPU workers)"
  for a in 1 2 3 4 5 6 7 8; do
    "$PY" -m quran.prepare_muaalem --out "$FULL_MUA" --fc-model-dir "$FC_DIR" --workers 48 && break
    log "prepare_muaalem attempt $a failed, retrying"; sleep 30
  done
  "$PY" - <<PYEOF
import pandas as pd
for d, splits in (("$FULL_EA", ("train", "validation", "test")), ("$FULL_MUA", ("train", "validation", "test_unseen"))):
    for s in splits:
        t = pd.read_csv(f"{d}/{s}.tsv", sep="\t"); print(d, s, len(t), "clips", round(t.duration.sum() / 3600, 1), "h")
PYEOF
  touch runs/FULLPREP-DONE
  log "full prep done"
  exit 0
fi

# ---- train ----
[ -f runs/FULLPREP-DONE ] || { log "full prep not finished"; exit 1; }
export PREPARED_DIR=$FULL_EA PREPARED_MUAALEM_DIR=$FULL_MUA
OUT=$ROOT/runs-full
mkdir -p "$OUT"
tmux new-session -d -s hfsync-full "while true; do $ROOT/.venv/bin/hf upload $HF_REPO $ROOT/runs results/optA-full --private --include 'full-*.log' --include 'train-full.log' --include '*.csv' --include 'gpu.log' --commit-message 'optA full logs' >> $ROOT/runs/hf_sync_full.log 2>&1; [ -f $ROOT/runs/FULL-DONE ] && exit 0; sleep 600; done" 2>/dev/null || true
tmux new-session -d -s ckptsync "while true; do sleep 3600; d=\$(ls -td $OUT/ckpts/*/ 2>/dev/null | head -1); [ -n \"\$d\" ] && $ROOT/.venv/bin/hf upload $HF_REPO \$d optA-full/ckpts --private --include '*.ckpt' --commit-message 'optA full ckpts' >> $ROOT/runs/hf_sync_full.log 2>&1; [ -f $ROOT/runs/FULL-DONE ] && exit 0; done" 2>/dev/null || true
log "full train: r128 + mlp128, kd 1, batch 24, LR $LR, 3 epochs, early stop"
for attempt in $(seq 1 20); do
  if "$PY" training_code/train.py "${TRAIN_ARGS[@]}" --name optA-full --epochs 3 --early_stop --out_dir "$OUT" \
      --dataset EVERYAYAH-ALIGNED MUAALEM-ALIGNED --rank 128 --mlp_rank 128 --distill_weight 1 \
      --batch_size 24 --learning_rate "$LR" --lora_dropout 0.05 \
      --lr_schedule cosine --warmup_steps 500 --bucket_batches \
      --ckpt auto --ckpt_every_n_steps 1000 --val_check_interval 0.25 --limit_val_batches 1.0 --top_k 2 2>&1 | tee -a runs/train-full.log; then
    log "full train finished"; touch runs/FULL-DONE; exit 0
  fi
  log "full train attempt $attempt failed, resuming in 60 s"; sleep 60
done
log "full train gave up"; exit 1
