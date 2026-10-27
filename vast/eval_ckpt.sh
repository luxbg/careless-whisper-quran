#!/usr/bin/env bash
# On the box, next to training: base vs a training ckpt, real 300 ms streaming, on a validation sample
# (200 EveryAyah + 8 per Muaalem mushaf) and on Muaalem test_unseen (200 per reciter). Niced; one eval at a time
# (two at once took VRAM to 39/40 GB next to training).
# Usage: vast/eval_ckpt.sh <ckpt> <name>     (tmux "evalck"; out runs/eval-<name>/)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
CK=$1 NAME=$2 O=runs/eval-$2
if [ -z "${TMUX:-}" ]; then
  mkdir -p "$O"; ln -f "$CK" "$O/ckpt.ckpt"  # hard link: top-k rotation can't delete it mid-eval
  tmux new-session -d -s evalck "nice -n 10 bash $0 $O/ckpt.ckpt $NAME 2>&1 | tee -a $O/run.log" 2>/dev/null || echo "already running"
  echo "eval in tmux 'evalck'; log $O/run.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }
"$PY" - "$O" <<'PYEOF'
import sys, pandas as pd
o = sys.argv[1]
ea = pd.read_csv("prepared-full/validation.tsv", sep="\t").sample(200, random_state=0)
mu = pd.read_csv("prepared-muaalem-full/validation.tsv", sep="\t")
mu = mu.groupby("moshaf_id", group_keys=False).apply(lambda g: g.sample(min(8, len(g)), random_state=0))
v = pd.concat([ea.assign(source="everyayah"), mu.assign(source="muaalem")])
v.to_csv(f"{o}/val_sample.tsv", sep="\t", index=False)
u = pd.read_csv("prepared-muaalem-full/test_unseen.tsv", sep="\t")
u = u.groupby("moshaf_id", group_keys=False).apply(lambda g: g.sample(200, random_state=0))
u.to_csv(f"{o}/unseen_sample.tsv", sep="\t", index=False)
print("val", len(v), "unseen", len(u))
PYEOF
E="$PY -m quran.eval_streaming --base $BASE_PT --device cuda --limit 0 --progress-every 50"
S=(--lora "$CK" --chunk-ms 300 --look-back 8 --max-tokens 8)
log "evals start"
FAIL=0
$E "${S[@]}" --tsv $O/val_sample.tsv --group-by source --out $O/stream-val.json > $O/stream-val.log 2>&1 || FAIL=1
$E --offline --tsv $O/val_sample.tsv --group-by source --out $O/base-val.json > $O/base-val.log 2>&1 || FAIL=1
$E "${S[@]}" --tsv $O/unseen_sample.tsv --group-by moshaf_id --out $O/stream-unseen.json > $O/stream-unseen.log 2>&1 || FAIL=1
$E --offline --tsv $O/unseen_sample.tsv --group-by moshaf_id --out $O/base-unseen.json > $O/base-unseen.log 2>&1 || FAIL=1
rm -f "$CK"; log "evals done (fail=$FAIL)"; touch $O/DONE
