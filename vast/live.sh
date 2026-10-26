#!/usr/bin/env bash
# On the box: one-screen progress view of every eval/prep log in runs/. From the Mac:
#   ssh -t -p <port> -i ~/.ssh/vastai_quran root@<host> "watch -n 10 bash /workspace/careless-whisper-quran/vast/live.sh"
cd /workspace/careless-whisper-quran/runs || exit 1
echo "box time $(date -u +%T) UTC   up $(uptime -p)"
echo
printf "%-30s %s\n" RUN PROGRESS
for f in prep-unseen.log prep-seen.log offline-*.log s24900-*.log; do
  [ -f "$f" ] || continue
  if grep -q '"scoring"' "$f"; then
    p=$(grep -o '"raw": {"wer": [0-9.]*, "cer": [0-9.]*}' "$f" | head -1 | sed 's/"raw": //')
    printf "%-30s DONE  raw %s\n" "${f%.log}" "$p"
  elif grep -q 'Error' "$f"; then
    printf "%-30s ERROR %s\n" "${f%.log}" "$(grep Error "$f" | tail -1 | cut -c1-80)"
  else
    printf "%-30s %s\n" "${f%.log}" "$(grep -o '\[.*clips.*' "$f" | tail -1 | cut -c1-90)"
  fi
done
echo
echo "GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader)"
echo "HF sync: $(tail -1 hf_sync.log 2>/dev/null)"
echo "baseline: $(tail -1 baseline.log)"
ls BASELINE-DONE OFFLINE24900-DONE 2>/dev/null | sed 's/^/marker: /'
