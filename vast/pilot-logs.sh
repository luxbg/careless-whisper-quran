#!/usr/bin/env bash
# From the Mac: follow the pilot's log live (prep -> train -> eval). Ctrl-C stops watching only.
# Usage: vast/pilot-logs.sh [ssh-port] [ssh-host]      (defaults: the Quebec 4090)
#        vast/pilot-logs.sh status                     (one-shot summary, no follow)
PORT=${1:-42953} HOST=${2:-142.112.39.215}
[ "$1" = status ] && { PORT=42953; HOST=142.112.39.215; MODE=status; }
SSH="ssh -t -p $PORT -i ${SSH_KEY:-$HOME/.ssh/vastai_quran} -o LogLevel=ERROR root@$HOST"
R=/workspace/careless-whisper-quran/runs

if [ "${MODE:-}" = status ]; then
  $SSH "grep -E 'PILOT_|_DONE|wrote|Traceback|Error' $R/pilot.log | grep -v -i warn | tail -15;
        echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader;
        ls $R/ckpts/*pilot*/steps_checkpoint 2>/dev/null"
else
  # tr turns progress-bar carriage returns into lines so tail shows live step counts
  $SSH "tail -n 40 -F $R/pilot.log | tr '\r' '\n' | grep --line-buffered -v -i 'warn\|memcpy'"
fi
