"""Streaming eval that keeps everything per clip (every chunk's partial text, per-word lags) for review pages.

    python -m quran.eval_detail --base models/quran-turbo.pt --lora <ckpt> --tsv <manifest> --out <json>
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import pandas as pd

from quran.eval_streaming import SAMPLE_RATE, load_trained, read_word_ends, stream_clip, word_lags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk-ms", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    model = load_trained(args.base, args.lora, args.device)
    df = pd.read_csv(args.tsv, sep="\t")
    clips = []
    for n, row in enumerate(df.itertuples(), 1):
        audio, sr = sf.read(row.wav_path, dtype="float32")
        assert sr == SAMPLE_RATE
        steps = stream_clip(model, audio, args.chunk_ms, 1, 0, args.device, 8, 8, 0)
        ref = row.raw_text.split()
        ends = read_word_ends(row.tg_path)
        stable, first = word_lags(steps, ref, ends)
        clips.append(dict(file=row.file, ayah=int(row.ayah), part=int(row.part), dur=len(audio) / SAMPLE_RATE,
                          ref=row.raw_text, hyp=steps[-1][2] if steps else "", word_ends=ends,
                          stable_lag=stable, first_lag=first,
                          steps=[[round(t, 2), round(c * 1000), s] for t, c, s in steps]))
        print(f"{n}/{len(df)} {row.file}", flush=True)
    args.out.write_text(json.dumps(dict(lora=str(args.lora), chunk_ms=args.chunk_ms, clips=clips), ensure_ascii=False))


if __name__ == "__main__":
    main()
