# De-echo the Taraweeh surah recordings (data/taraweeh-1446/NNN.m4a) with MelBand Roformer De-Reverb (anvuew,
# picked by ear over UVR-DeEcho-DeReverb on surahs 112-114) and write 16 kHz mono FLAC for the eval.
# Runs in its own venv (/workspace/uvr: audio-separator, torch 2.5.1+cu121), not the training one.
# Resumable: skips surahs whose FLAC exists. Usage: /workspace/uvr/bin/python vast/deecho_taraweeh.py [first last]
import os
import subprocess
import sys
import time
from pathlib import Path

from audio_separator.separator import Separator

ROOT = Path("/workspace/careless-whisper-quran/data")
SRC, OUT, TMP = ROOT / "taraweeh-1446", ROOT / "taraweeh-1446-deecho", ROOT / "taraweeh-1446-deecho/tmp"
MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
FFMPEG = "/workspace/uvr/bin/ffmpeg"
first, last = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (1, 114)
TMP.mkdir(parents=True, exist_ok=True)

sep = Separator(output_dir=str(TMP), model_file_dir="/workspace/uvr/models", output_format="WAV",
                output_single_stem="noreverb", log_level=30)
sep.load_model(MODEL)
for n in range(first, last + 1):
    src, out = SRC / f"{n:03d}.m4a", OUT / f"{n:03d}.flac"
    if out.exists() or not src.exists():
        continue
    t = time.time()
    wav = TMP / f"{n:03d}.wav"  # the model works at 44.1 kHz stereo
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(src), "-ar", "44100", "-ac", "2", str(wav)], check=True)
    stem = TMP / sep.separate(str(wav))[0]
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(stem), "-ar", "16000", "-ac", "1", str(out) + ".part.flac"],
                   check=True)
    os.replace(str(out) + ".part.flac", out)  # whole file or nothing, so a resume never trusts a half-written one
    wav.unlink(); stem.unlink()
    print(f"[{time.strftime('%H:%M:%S')}] {n:03d} done in {time.time() - t:.0f} s", flush=True)
print("ALL DONE", flush=True)
