#!/usr/bin/env bash
# Back up a training run's checkpoints to HF without filling the account: HF keeps every replaced version in
# history (1.34 GB each), so upload only the best-val checkpoints (checkpoint/) when they change, and
# last.ckpt at most every LAST_EVERY_H hours. Step checkpoints stay on the box only, unless STEPS_FROM=N: then
# every steps-checkpoint-step=M.ckpt with M >= N is uploaded once (listed in STEPS_DONE, so restarts skip them).
# Usage (on the box, in tmux): [STEPS_FROM=15000] vast/ckpt_sync.sh <run out dir> <hf path prefix> <done marker>
set -u
OUT=$1 PREFIX=$2 DONE=$3
HF=${HF:-/workspace/careless-whisper-quran/.venv/bin/hf}
HF_REPO=${HF_REPO:-Luxbg/quran-turbo-streaming-lora}
LAST_EVERY_H=${LAST_EVERY_H:-6}
LOG=${LOG:-/workspace/careless-whisper-quran/runs/hf_sync_full.log}
STEPS_FROM=${STEPS_FROM:-}
STEPS_DONE=${STEPS_DONE:-/workspace/careless-whisper-quran/runs/ckpt_steps_uploaded.txt}
best_now() { (cd "$1" && ls -l --time-style=+%s checkpoint/*.ckpt 2>/dev/null | awk '{print $6, $7}' | sort | tr '\n' ' '); }
d=$(ls -td "$OUT"/ckpts/*/ 2>/dev/null | head -1)
seen=${SEEN_CURRENT:+$(best_now "$d")}  # SEEN_CURRENT=1: what is there now is already on HF
last_up=$(date +%s)
log() { echo "[$(date -u +%FT%TZ)] ckpt_sync: $*" >> "$LOG"; }
while true; do
  d=$(ls -td "$OUT"/ckpts/*/ 2>/dev/null | head -1)
  if [ -n "$d" ]; then
    best=$(best_now "$d")
    if [ -n "$best" ] && [ "$best" != "$seen" ]; then
      sleep 120  # let Lightning finish writing
      log "best ckpts changed, uploading: $best"
      "$HF" upload "$HF_REPO" "$d/checkpoint" "$PREFIX/checkpoint" --private --include '*.ckpt' \
        --commit-message "best ckpts" >> "$LOG" 2>&1 && seen=$best
    fi
    if [ -n "$STEPS_FROM" ]; then
      for f in "$d"/steps_checkpoint/steps-checkpoint-step=*.ckpt; do
        [ -f "$f" ] || continue
        b=$(basename "$f"); n=$(echo "$b" | grep -oE '[0-9]+' | sed 's/^0*//')
        [ "${n:-0}" -ge "$STEPS_FROM" ] || continue
        grep -qxF "$b" "$STEPS_DONE" 2>/dev/null && continue
        [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 120 ] || continue  # let Lightning finish writing
        tmp="$d/steps_checkpoint/.upload-$b"; ln -f "$f" "$tmp"  # survives Lightning's top-k deletion mid-upload
        log "uploading step ckpt $b"
        "$HF" upload "$HF_REPO" "$tmp" "$PREFIX/steps_checkpoint/$b" --private \
          --commit-message "step ckpt $n" >> "$LOG" 2>&1 && echo "$b" >> "$STEPS_DONE"
        rm -f "$tmp"
      done
    fi
    if [ $(( $(date +%s) - last_up )) -ge $(( LAST_EVERY_H * 3600 )) ] && [ -f "$d/steps_checkpoint/last.ckpt" ]; then
      log "uploading last.ckpt"
      "$HF" upload "$HF_REPO" "$d/steps_checkpoint/last.ckpt" "$PREFIX/steps_checkpoint/last.ckpt" --private \
        --commit-message "last ckpt" >> "$LOG" 2>&1 && last_up=$(date +%s)
    fi
  fi
  [ -f "$DONE" ] && { log "run done, final last.ckpt"; "$HF" upload "$HF_REPO" "$d/steps_checkpoint/last.ckpt" "$PREFIX/steps_checkpoint/last.ckpt" --private --commit-message "final last ckpt" >> "$LOG" 2>&1; exit 0; }
  sleep 600
done
