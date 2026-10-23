#!/usr/bin/env bash
# Vast "on-start script": after an interruptible instance is stopped and restarted,
# resume whatever was training (runs/MODE) unless it already finished.
ROOT=/workspace/careless-whisper-quran
MODE=$(cat "$ROOT/runs/MODE" 2>/dev/null) || exit 0
[ -f "$ROOT/runs/DONE-$MODE" ] && exit 0
bash "$ROOT/vast/train.sh" "$MODE"
