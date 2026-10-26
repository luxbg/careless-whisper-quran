#!/usr/bin/env bash
# From the Mac: every 10 s fetch the box's status JSON (vast/status_json.py), every 60 s the Vast billing,
# into hf_work/dashboard/ for hf_work/dashboard/index.html (served by the hf-work-files preview server).
# Usage: vast/dashboard_poll.sh        (box from runs-box/BOX, set by vast/remote.sh set)
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=$REPO/hf_work/dashboard
mkdir -p "$OUT"
cp "$REPO/vast/${DASH:-dashboard_full.html}" "$OUT/index.html"   # DASH=dashboard.html for the baseline view
read -r ID PORT HOST < "$REPO/runs-box/BOX"
i=0
while true; do
  ssh -p "$PORT" -i "$HOME/.ssh/vastai_quran" -o ConnectTimeout=15 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o LogLevel=ERROR root@"$HOST" \
    "python3 /workspace/careless-whisper-quran/vast/status_json.py" 2>/dev/null | grep '^{' > "$OUT/status.tmp" \
    && [ -s "$OUT/status.tmp" ] && mv "$OUT/status.tmp" "$OUT/status.json"
  if [ $((i % 6)) -eq 0 ]; then
    VAST="$REPO/.venv-tools/bin/vastai" "$REPO/.venv/bin/python" - "$ID" > "$OUT/billing.tmp" <<'PY' && mv "$OUT/billing.tmp" "$OUT/billing.json"
import json, os, subprocess, sys
v = os.environ["VAST"]
inst = json.loads(subprocess.run([v, "show", "instance", sys.argv[1], "--raw"], capture_output=True, text=True).stdout)
user = json.loads(subprocess.run([v, "show", "user", "--raw"], capture_output=True, text=True).stdout)
print(json.dumps({"gpu": inst.get("gpu_name"), "dph": inst.get("dph_total"), "start": inst.get("start_date"),
                  "status": inst.get("actual_status"), "credit": user.get("credit")}))
PY
  fi
  tail -n 300 "$REPO/runs-box/session.log" | "$REPO/.venv/bin/python" -c "import json,sys; print(json.dumps({'lines': sys.stdin.read().splitlines()}, ensure_ascii=False))" > "$OUT/session.tmp" && mv "$OUT/session.tmp" "$OUT/session.json"
  i=$((i + 1))
  sleep 10
done
