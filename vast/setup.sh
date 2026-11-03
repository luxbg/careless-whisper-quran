#!/usr/bin/env bash
# On the box, once: system deps, venv, model conversion, GPU sanity checks.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$ROOT"

command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg tmux >/dev/null)
command -v tmux >/dev/null || apt-get install -y -qq tmux >/dev/null

# Reuse the image's CUDA torch (system site-packages) instead of pulling a second 2.5 GB build.
# Always `python -m pip`: on some Vast images bare `pip` belongs to another interpreter.
if [ ! -x "$PY" ]; then
  python3 -m venv --system-site-packages .venv
fi
if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  grep -v -E '^(torch|torchaudio)$' requirements-quran.txt > /tmp/req.txt
  "$PY" -c "import torchaudio" 2>/dev/null || echo torchaudio >> /tmp/req.txt
else
  echo "image torch has no CUDA; installing torch from PyPI"
  cp requirements-quran.txt /tmp/req.txt
fi
"$PY" -m pip install -q --upgrade pip
# keep the image's CUDA torch: a dependency pulling a newer torch would need a newer driver than some hosts have
"$PY" -c "import torch, torchaudio; print(f'torch=={torch.__version__}\ntorchaudio=={torchaudio.__version__}')" > /tmp/torch-pin.txt 2>/dev/null \
  && export PIP_CONSTRAINT=/tmp/torch-pin.txt
"$PY" -m pip install -q -r /tmp/req.txt hf_transfer "huggingface_hub[cli]" "brotli>=1.2"  # .venv/bin/hf for logs sync + data

"$PY" - <<'PYEOF'
import torch, onnxruntime as ort
assert torch.cuda.is_available(), "no CUDA in torch"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(), f"{torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GB")
print("bf16", torch.cuda.is_bf16_supported(), "| onnxruntime", ort.__version__, ort.get_available_providers())
PYEOF

[ -f "$BASE_PT" ] || "$PY" -m quran.convert_hf_to_openai --out "$BASE_PT" --dtype float32
[ -n "${NO_FC:-}" ] || for f in model.onnx tokens.txt tokenizer.model; do [ -f "$FC_DIR/$f" ] || { echo "missing $FC_DIR/$f: run vast/push.sh from the Mac"; exit 1; }; done
df -h /workspace | tail -1
echo "setup done. next: bash vast/bench.sh   (or vast/prep.sh pilot)"
