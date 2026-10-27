#!/usr/bin/env bash
# On the box: publish prepared-muaalem-full/ as the public HF dataset Luxbg/quran-muaalem-aligned, the same layout as
# Luxbg/quran-everyayah-aligned. One tar per mushaf, packed, uploaded and deleted one at a time so disk use stays
# ~3 GB above the data; files already in the repo are skipped (re-run to resume). Runs niced next to training.
# Usage: vast/publish_muaalem.sh    (tmux "muapub"; log runs/publish_muaalem.log)
set -euo pipefail
ROOT=/workspace/careless-whisper-quran
SRC=$ROOT/prepared-muaalem-full
REPO=${REPO:-Luxbg/quran-muaalem-aligned}
STAGE=$ROOT/muapub-stage
HF=$ROOT/.venv/bin/hf
if [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s muapub "nice -n 19 ionice -c3 bash $0 2>&1 | tee -a $ROOT/runs/publish_muaalem.log" 2>/dev/null || echo "already running"
  echo "publishing in tmux 'muapub'; log runs/publish_muaalem.log"; exit 0
fi
log() { echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p "$STAGE/meta" "$STAGE/train"
"$ROOT/.venv/bin/python" -c "from huggingface_hub import create_repo; create_repo('$REPO', repo_type='dataset', private=False, exist_ok=True)"
have=$("$ROOT/.venv/bin/python" -c "from huggingface_hub import list_repo_files; print(' '.join(list_repo_files('$REPO', repo_type='dataset')))")
up() {  # up <local file> <path in repo>
  case " $have " in *" $2 "*) log "skip $2 (already there)"; return 0;; esac
  for a in 1 2 3 4 5; do "$HF" upload "$REPO" "$1" "$2" --repo-type dataset --commit-message "add $2" > /dev/null && { log "uploaded $2"; return 0; }; sleep 60; done
  log "FAILED $2"; return 1
}
up "$ROOT/hf_work/muaalem-aligned/README.md" README.md
for s in train validation test_unseen; do cp "$SRC/$s.tsv" "$STAGE/meta/"; up "$STAGE/meta/$s.tsv" "meta/$s.tsv"; done
case " $have " in *" meta/manifests.tar "*) ;; *) tar cf "$STAGE/meta/manifests.tar" -C "$SRC" manifests; up "$STAGE/meta/manifests.tar" meta/manifests.tar; rm -f "$STAGE/meta/manifests.tar";; esac
for s in validation test_unseen; do
  case " $have " in *" $s.tar "*) continue;; esac
  tar cf "$STAGE/$s.tar" -C "$SRC" "$s"; up "$STAGE/$s.tar" "$s.tar"; rm -f "$STAGE/$s.tar"
done
for d in "$SRC"/train/audio/moshaf_*; do
  m=$(basename "$d")
  case " $have " in *" train/$m.tar "*) log "skip train/$m.tar"; continue;; esac
  tar cf "$STAGE/train/$m.tar" -C "$SRC" "train/audio/$m"; up "$STAGE/train/$m.tar" "train/$m.tar"; rm -f "$STAGE/train/$m.tar"
done
rm -rf "$STAGE"
log "publish done: https://huggingface.co/datasets/$REPO"
