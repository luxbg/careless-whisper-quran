#!/usr/bin/env bash
# On the box: push status_json.py to the hosted dashboard (vercel-dash/) every INTERVAL s, so it works with the Mac off.
# Needs /root/.config/quran-dash/{url,push_token}. Usage: vast/push_status.sh   (tmux "dashpush")
ROOT=/workspace/careless-whisper-quran
CFG=/root/.config/quran-dash
INTERVAL=${INTERVAL:-3}
if [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s dashpush "nice -n 10 bash $0" 2>/dev/null || echo "already running"; exit 0
fi
while true; do
  "$ROOT/.venv/bin/python" "$ROOT/vast/status_json.py" > /tmp/dash_status.json 2>/dev/null &&
    curl -sf -m 20 -X POST -H "x-push-token: $(cat $CFG/push_token)" -H "Content-Type: application/json" \
      --data-binary @/tmp/dash_status.json "$(cat $CFG/url)/api/push?k=status" > /dev/null || echo "[$(date -u +%T)] push failed"
  sleep "$INTERVAL"
done
