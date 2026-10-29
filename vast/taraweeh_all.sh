#!/usr/bin/env bash
# Whole Taraweeh 1446 (114 surahs, data/taraweeh-1446/NNN.m4a, with echo) -> ayah clips -> 300 ms streaming eval of
# the epoch-2 checkpoint, every partial kept (quran/eval_detail.py). Everything stays under runs/taraweeh/ and
# data/taraweeh-ayahs/ so any clip can be listened to / excluded later. Resumable: aligned surahs and evaluated
# clips are skipped. Usage (box, tmux "taraweeh"): [SHARDS=6 PAR=24] bash vast/taraweeh_all.sh
set -uo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"
O=runs/taraweeh A=data/taraweeh-ayahs CK=runs/ep2-best-34722.ckpt
SHARDS=${SHARDS:-6} PAR=${PAR:-16}
export ALIGN_DEV=${ALIGN_DEV:-cuda}
mkdir -p $O $A
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $O/run.log; }

log "align start ($PAR surahs at a time, log-probs on ${ALIGN_DEV:-cuda})"
ls -S data/taraweeh-1446/*.m4a | while read f; do  # biggest first, so al-Baqarah does not finish last
  n=$(basename $f .m4a)
  [ -f $A/$n/manifest.tsv ] || echo $f
done | xargs -P $PAR -I{} bash -c 'f={}; n=$(basename $f .m4a); '"$PY"' -m quran.align_surah $f $((10#$n)) '"$A"'/$n --no-review --threads 4 --device ${ALIGN_DEV:-cuda} > '"$A"'/$n.log 2>&1 && echo "aligned $n $(tail -2 '"$A"'/$n.log | head -1)" >> '"$O"'/run.log || echo "ALIGN FAILED $n" >> '"$O"'/run.log'
head -1 $A/001/manifest.tsv > $O/manifest.tsv
for m in $A/*/manifest.tsv; do tail -n +2 $m; done >> $O/manifest.tsv
log "align done: $(ls $A/*/manifest.tsv | wc -l) surahs, $(($(wc -l < $O/manifest.tsv) - 1)) clips"

log "eval start ($SHARDS shards on one GPU)"
for k in $(seq 0 $((SHARDS - 1))); do
  $PY -m quran.eval_detail --base $BASE_PT --lora $CK --tsv $O/manifest.tsv --out $O/detail-$k.json \
    --shard $k --shards $SHARDS > $O/eval-$k.log 2>&1 &
done
wait
log "eval done: $(grep -l DONE $O/eval-*.log | wc -l)/$SHARDS shards"
touch $O/DONE
