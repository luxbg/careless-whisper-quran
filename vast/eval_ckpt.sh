#!/usr/bin/env bash
# On the box, next to training: a training ckpt on the baseline sets (docs/plan-muaalem.md), so numbers compare with
# base (unseen 0.47%, EveryAyah 0.81%) and step 24.9k (3.31% / 4.62% at 300 ms):
#   unseen = the baseline's 577 Amer + Al-Akhdar segments (runs/eval-base-sets/unseen577.tsv), EveryAyah test 300 (fixed
#   seed-0 sample; the full test set is 1963 clips, ~10 h).
# Two chains in parallel, niced: real 300 ms streaming, and whole-clip with the block mask (what training validation
# measures). Both together take ~7 GB VRAM; check headroom first (training ~22 GB with SDPA).
# OFFLINE=0: streaming chain only.
# Usage: [NU=150 NE=100 OFFLINE=1] vast/eval_ckpt.sh <ckpt> <name>   (NU/NE = random sample sizes, 0 = baseline sets: all 577 / 300)     (tmux "evalck"; out runs/eval-<name>/)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
CK=$1 NAME=$2 O=runs/eval-$2
if [ -z "${TMUX:-}" ]; then
  mkdir -p "$O"; ln -f "$CK" "$O/ckpt.ckpt"  # hard link: top-k rotation can't delete it mid-eval
  tmux new-session -d -s evalck "NU=${NU:-150} NE=${NE:-100} OFFLINE=${OFFLINE:-1} nice -n 10 bash $0 $O/ckpt.ckpt $NAME 2>&1 | tee -a $O/run.log" 2>/dev/null || echo "already running"
  echo "eval in tmux 'evalck'; log $O/run.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }
U=runs/eval-base-sets/unseen577.tsv
NE=${NE:-100}; [ "$NE" = 0 ] && NE=300  # --limit 0 would mean all 1963
E="$PY -m quran.eval_streaming --base $BASE_PT --lora $CK --device cuda --progress-every 50"
S=(--chunk-ms 300 --look-back 8 --max-tokens 8)
G=(--group-by moshaf_id style reciter)
log "evals start"
{ $E "${S[@]}" --limit ${NU:-150} --tsv $U "${G[@]}" --out $O/stream300-unseen.json > $O/stream300-unseen.log 2>&1
  $E "${S[@]}" --limit $NE --tsv "$PREPARED_DIR/test.tsv" --group-by reciter --out $O/stream300-everyayah.json > $O/stream300-everyayah.log 2>&1; } &
P1=$!
P2=
[ "${OFFLINE:-1}" = 0 ] || { $E --offline --limit ${NU:-150} --tsv $U "${G[@]}" --out $O/offline-unseen.json > $O/offline-unseen.log 2>&1
  $E --offline --limit $NE --tsv "$PREPARED_DIR/test.tsv" --group-by reciter --out $O/offline-everyayah.json > $O/offline-everyayah.log 2>&1; } &
[ "${OFFLINE:-1}" = 0 ] || P2=$!
FAIL=0; for p in $P1 $P2; do wait $p || FAIL=1; done
rm -f "$CK"; log "evals done (fail=$FAIL)"; touch $O/DONE
