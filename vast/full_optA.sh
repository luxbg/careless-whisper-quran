#!/usr/bin/env bash
# On the box: option A full run (docs/plan-muaalem.md), after the pilot (vast/pilot_optA.sh).
#   vast/full_optA.sh prep    all EveryAyah train reciters (aligned tars from HF) + all of Muaalem, into separate dirs
#                             (prepared-full/ TSVs pointing at prepared/ audio; prepared-muaalem-full/), so a running
#                             pilot is untouched. CPU only (FastConformer on 48 workers); safe next to GPU training.
#   vast/full_optA.sh train   LoRA r128 + MLP 128, distillation, base-model optimizer settings, up to 3 epochs with early
#                             stop on val WER (EveryAyah + Muaalem validation), resumes from last.ckpt after a crash.
#   Epoch 3 on a new box (hf logged in; push with NO_FC=1, then NO_FC=1 setup.sh: alignment is not redone):
#   vast/full_optA.sh pull    published data + the epoch-2 checkpoint + old logs from HF, instead of prep
#   vast/full_optA.sh bench   60 timed steps at --slice_group 1, 5, 10 (peak memory in the BENCHMARK lines)
#   EARLY_STOP=0 REQUIRE_RESUME=1 [GRAD_CKPT=0] [SLICE_GROUP=5] vast/full_optA.sh train
#                             EARLY_STOP=0: two val checks without a new best WER would end it midway through the decay
# Each runs in its own tmux session (full<mode>); logs in runs/, synced to HF results/optA-full/ (+ checkpoints
# every hour under optA-full/ckpts/).
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
MODE=${1:?prep, pull, bench or train}
HF_REPO=${HF_REPO:-Luxbg/quran-turbo-streaming-lora}
LR=${LR:-5e-5}
EARLY_STOP=${EARLY_STOP:-1}
GRAD_CKPT=${GRAD_CKPT:-1}
SLICE_GROUP=${SLICE_GROUP:-1}
SLICE_TOKENS=${SLICE_TOKENS:-24000}
REQUIRE_RESUME=${REQUIRE_RESUME:-}
FULL_EA=$ROOT/prepared-full
FULL_MUA=$ROOT/prepared-muaalem-full
HF=$ROOT/.venv/bin/hf
OUT=$ROOT/runs-full
RUN_DIR=LoRA_streamed_whisper_quran-turbo_EVERYAYAH-ALIGNED-MUAALEM-ALIGNED_24_optA-full_random-masking30_LR-5e-05_r128-mlp128_kd1_g15_eg1_top2_full-streamTrue_random-orderFalse_fraction1

if [ -z "${TMUX:-}" ]; then
  mkdir -p runs
  S=$([ "$MODE" = train ] && echo full || echo "full$MODE")
  tmux new-session -d -s "$S" "LR=$LR EARLY_STOP=$EARLY_STOP GRAD_CKPT=$GRAD_CKPT SLICE_GROUP=$SLICE_GROUP SLICE_TOKENS=$SLICE_TOKENS BENCH_GROUPS='${BENCH_GROUPS:-}' REQUIRE_RESUME=$REQUIRE_RESUME bash $0 $MODE 2>&1 | tee -a $ROOT/runs/full-$MODE.log" 2>/dev/null || echo "already running"
  echo "$MODE in tmux '$S'; log runs/full-$MODE.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }
FLAGS=(--name optA-full --epochs 3 --dataset EVERYAYAH-ALIGNED MUAALEM-ALIGNED --rank 128 --mlp_rank 128 --distill_weight 1
  --batch_size 24 --learning_rate "$LR" --lora_dropout 0.05 --lr_schedule cosine --warmup_steps 500 --bucket_batches)
without_grad_ckpt() { local a; ARGS=(); for a in "${TRAIN_ARGS[@]}"; do [ "$a" = --grad_checkpointing ] || ARGS+=("$a"); done; }

if [ "$MODE" = pull ]; then
  "$HF" auth whoami >/dev/null || { log "log in first: $HF auth login"; exit 1; }
  fetch() {  # fetch <dataset> <dir>: download, unpack and delete each tar, TSVs next to the data
    [ -f "$2/.fetched" ] && return 0  # the tars are gone once unpacked: a rerun would download them all again
    mkdir -p "$2"
    for a in 1 2 3 4 5; do "$HF" download "$1" --repo-type dataset --local-dir "$2" --exclude 'meta/*.tar' && break; [ "$a" = 5 ] && exit 1; sleep 30; done
    (cd "$2"; for t in *.tar train/*.tar; do [ -f "$t" ] && tar xf "$t" && rm "$t"; done)
    touch "$2/.fetched"
  }
  log "pull: EveryAyah"
  fetch Luxbg/quran-everyayah-aligned "$PREPARED_DIR"
  mkdir -p "$FULL_EA"; cp "$PREPARED_DIR"/meta/*.tsv "$FULL_EA"/
  log "pull: Muaalem"
  fetch Luxbg/quran-muaalem-aligned "$FULL_MUA"
  cp "$FULL_MUA"/meta/*.tsv "$FULL_MUA"/
  log "pull: epoch-2 checkpoint and old logs"
  T=$ROOT/hf-pull
  mkdir -p "$OUT/ckpts/$RUN_DIR/steps_checkpoint" "$OUT/logs"
  if [ ! -f "$OUT/ckpts/$RUN_DIR/steps_checkpoint/last.ckpt" ]; then
    "$HF" download "$HF_REPO" optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt --local-dir "$T"
    mv "$T"/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt "$OUT/ckpts/$RUN_DIR/steps_checkpoint/last.ckpt"
  fi
  # the sync below replaces these on HF, so continue them (new lines, next version_N) instead of starting over
  "$HF" download "$HF_REPO" --include 'results/optA-full/train-full.log' --include 'results/optA-full/lightning-logs/*' --local-dir "$T"
  cp "$T"/results/optA-full/train-full.log runs/
  cp -r "$T"/results/optA-full/lightning-logs/. "$OUT/logs/"
  rm -rf "$T"
  # 17362 batches/epoch is what the checkpoint's cosine schedule and sampler position assume
  "$PY" - "$FULL_EA" "$FULL_MUA" <<'PYEOF'
import os, sys
import pandas as pd
n = 0
for d, splits in zip(sys.argv[1:], (("train", "validation"), ("train", "validation"))):
    for s in splits:
        t = pd.read_csv(f"{d}/{s}.tsv", sep="\t")
        missing = [p for c in ("wav_path", "tg_path") for p in t[c].unique() if not os.path.exists(p)]
        assert not missing, f"{d}/{s}: {len(missing)} files missing, e.g. {missing[0]}"
        print(d, s, len(t), "clips, all files present")
        n += len(t) if s == "train" else 0
assert n // 24 == 17362, f"{n} train clips = {n // 24} batches, the run had 17362"
PYEOF
  touch runs/FULLPREP-DONE
  log "pull done: next bench, then train"
  exit 0
fi

if [ "$MODE" = bench ]; then
  [ -f runs/FULLPREP-DONE ] || { log "data not ready"; exit 1; }
  export PREPARED_DIR=$FULL_EA PREPARED_MUAALEM_DIR=$FULL_MUA
  for g in ${BENCH_GROUPS:-1 5 10}; do
    log "slice_group $g, tokens $SLICE_TOKENS"
    "$PY" training_code/train.py "${TRAIN_ARGS[@]}" "${FLAGS[@]}" --slice_group "$g" --slice_group_tokens "$SLICE_TOKENS" --out_dir "$ROOT/runs-bench" --benchmark 60 2>&1 | grep -E "^BENCHMARK|Error|error" || true
  done
  rm -rf "$ROOT/runs-bench"
  log "bench done"
  exit 0
fi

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
mkdir -p "$OUT"
ARGS=("${TRAIN_ARGS[@]}")
[ "$GRAD_CKPT" = 1 ] || without_grad_ckpt
STOP=
[ "$EARLY_STOP" = 1 ] && STOP=--early_stop
tmux new-session -d -s hfsync-full "while true; do $ROOT/.venv/bin/hf upload $HF_REPO $ROOT/runs results/optA-full --private --include 'full-*.log' --include 'train-full.log' --include '*.csv' --include 'gpu.log' --commit-message 'optA full logs' >> $ROOT/runs/hf_sync_full.log 2>&1; $ROOT/.venv/bin/hf upload $HF_REPO $OUT/logs results/optA-full/lightning-logs --private --include '*.csv' --include '*.yaml' --commit-message 'optA full metrics' >> $ROOT/runs/hf_sync_full.log 2>&1; [ -f $ROOT/runs/FULL-DONE ] && exit 0; sleep 600; done" 2>/dev/null || true
tmux new-session -d -s ckptsync "bash $ROOT/vast/ckpt_sync.sh $OUT optA-full/ckpts $ROOT/runs/FULL-DONE" 2>/dev/null || true
log "full train: r128 + mlp128, kd 1, batch 24, LR $LR, 3 epochs, early stop $EARLY_STOP, grad ckpt $GRAD_CKPT"
export REQUIRE_RESUME
for attempt in $(seq 1 20); do
  if "$PY" training_code/train.py "${ARGS[@]}" "${FLAGS[@]}" $STOP --slice_group "$SLICE_GROUP" --slice_group_tokens "$SLICE_TOKENS" --out_dir "$OUT" \
      --ckpt auto --ckpt_every_n_steps 1000 --val_check_interval 0.25 --limit_val_batches 1.0 --top_k 2 2>&1 | tee -a runs/train-full.log; then
    log "full train finished"; touch runs/FULL-DONE; exit 0
  fi
  log "full train attempt $attempt failed, resuming in 60 s"; sleep 60
done
log "full train gave up"; exit 1
