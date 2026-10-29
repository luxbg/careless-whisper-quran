"""Rolling-window ASR (rolling_lab's engine = the app's RollingStreamingASR rules) on a whole file, as fast as it
decodes, plus clips to check every cut by ear.

    python -m quran.rolling_batch <audio> <out dir> [--ggml models/ggml/...bin]

Writes: result.json (windows, events, transcript), cuts.tsv (time, kind, last words before | first words after),
cutNN_at_SSS.ss.mp3 (2 s before | beep | 2 s after), all_cuts.mp3 (every cut clip, 1 s silence between, in order).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from quran.rolling_lab import DEFAULTS, ROOT, SR, Rolling, load_audio
from quran.stream_cpp import CppStreamer


def mp3(x, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-b:a", "96k", str(path)], input=x.astype(np.float32).tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--ggml", default=str(ROOT / "models/ggml/ggml-quran-stream-ep1-17360-q5_1.bin"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    x = load_audio(args.audio)
    s = CppStreamer(args.ggml, 300, 8, 8, flash_attn=False)
    sh = CppStreamer(args.ggml, 300, 8, 8, flash_attn=False)
    events = []
    eng = Rolling(s, sh, dict(DEFAULTS), events.append)
    t0, block, last = time.time(), SR // 50, 0
    for i in range(0, len(x), block):
        eng.add(x[i:i + block])
        while eng.step():
            pass
        if (i // SR) // 60 > last:
            last = (i // SR) // 60
            print(f"{last} min decoded, {time.time() - t0:.0f} s wall", flush=True)
    eng.add(np.zeros(SR * 2, np.float32))       # trailing silence settles the last words (as the lab's replay)
    while eng.step():
        pass
    wall = time.time() - t0
    transcript = " ".join(eng.display()[0])
    (out / "result.json").write_text(json.dumps(dict(audio=args.audio, model=Path(args.ggml).name, params=DEFAULTS,
                                                     wall_s=round(wall, 1), windows=eng.windows, events=events,
                                                     transcript=transcript), ensure_ascii=False, indent=1))

    beep = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(int(0.12 * SR)) / SR)
    gap = np.zeros(SR)
    rows, allc = ["n\tat_s\tlen_s\tkind\tbefore | after"], []
    ws = eng.windows
    for k, w in enumerate(ws):
        c = int(w["end"] * SR)
        clip = np.concatenate([x[max(0, c - 2 * SR):c], beep, x[c:c + 2 * SR]])
        mp3(clip, out / f"cut{k + 1:02d}_at_{w['end']:06.2f}.mp3")
        allc += [clip, gap]
        after = (ws[k + 1]["words"] if k + 1 < len(ws) else eng.last_text).split()[:3]
        rows.append(f"{k + 1}\t{w['end']:.2f}\t{w['end'] - w['start']:.2f}\t{w['kind']}\t"
                    f"{' '.join(w['words'].split()[-3:])} | {' '.join(after)}")
    if allc:
        mp3(np.concatenate(allc), out / "all_cuts.mp3")
    (out / "cuts.tsv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(f"{len(ws)} windows, {len(x) / SR:.0f} s audio in {wall:.0f} s wall")


if __name__ == "__main__":
    main()
