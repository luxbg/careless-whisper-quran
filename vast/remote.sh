#!/usr/bin/env bash
# From the Mac: run a command on the current Vast box and log it. Every call appends the UTC time, the
# command, its output and exit code to $LOG (default runs-box/session.log), so the whole session is on disk.
#   vast/remote.sh set <instance-id> <ssh-port> <ssh-host>   remember the box (runs-box/BOX)
#   vast/remote.sh <command...>                              run on the box (in /workspace/careless-whisper-quran)
#   vast/remote.sh note <text>                               log a note (e.g. rent / destroy output)
#   vast/remote.sh billing                                   log `vastai show instance` (price, uptime, status)
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=${BOX_DIR:-$REPO/runs-box}
LOG=${LOG:-$DIR/session.log}
mkdir -p "$DIR"
stamp() { date -u +%FT%TZ; }

case "${1:-}" in
  set)
    echo "$2 $3 $4" > "$DIR/BOX"
    echo "[$(stamp)] SET box id=$2 port=$3 host=$4" >> "$LOG"; exit 0 ;;
  note)
    shift; echo "[$(stamp)] NOTE $*" >> "$LOG"; exit 0 ;;
  billing)
    read -r ID _ _ < "$DIR/BOX"
    { echo "[$(stamp)] BILLING instance $ID"
      "$REPO/.venv-tools/bin/vastai" show instance "$ID" --raw | "$REPO/.venv/bin/python" -c \
        'import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ("actual_status","gpu_name","dph_total","start_date","duration","disk_space","inet_down")})'
      "$REPO/.venv-tools/bin/vastai" show user --raw | "$REPO/.venv/bin/python" -c \
        'import json,sys; print("credit", round(json.load(sys.stdin).get("credit", 0), 3))'
    } 2>&1 | tee -a "$LOG"; exit 0 ;;
esac

read -r ID PORT HOST < "$DIR/BOX"
CMD="$*"
{
  echo "[$(stamp)] \$ $CMD"
  ssh -p "$PORT" -i "${SSH_KEY:-$HOME/.ssh/vastai_quran}" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 \
    root@"$HOST" "cd /workspace/careless-whisper-quran 2>/dev/null; $CMD" 2>&1
  echo "[$(stamp)] exit $?"
} | tee -a "$LOG"
