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
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1, help="run N of these in parallel on one GPU: clip i goes to i %% N")
    args = ap.parse_args()
    model = load_trained(args.base, args.lora, args.device)
    df = pd.read_csv(args.tsv, sep="\t")
    long_ = df[df.duration > 29.9]  # past the model's 30 s window (a few long ayahs plus their edge gaps)
    if len(long_) and args.shard == 0:
        print("skipped, over 30 s: " + " ".join(long_.file), flush=True)
    df = df[df.duration <= 29.9]
    df = df.sort_values("duration", ascending=False).iloc[args.shard::args.shards]  # equal audio per shard
    # resume: clips already in --out are kept and skipped (it is rewritten every 50 clips)
    clips = json.loads(args.out.read_text())["clips"] if args.out.exists() else []
    done = {c["file"] for c in clips}
    save = lambda: args.out.write_text(json.dumps(dict(lora=str(args.lora), chunk_ms=args.chunk_ms, clips=clips),
                                                  ensure_ascii=False))
    for n, row in enumerate(df.itertuples(), 1):
        if row.file in done:
            continue
        audio, sr = sf.read(row.wav_path, dtype="float32")
        assert sr == SAMPLE_RATE
        steps = stream_clip(model, audio, args.chunk_ms, 1, 0, args.device, 8, 8, 0)
        ref = row.raw_text.split()
        ends = read_word_ends(row.tg_path)
        stable, first = word_lags(steps, ref, ends)
        clips.append(dict(file=row.file, surah=int(row.file[:3]), ayah=int(row.ayah), part=int(row.part), dur=len(audio) / SAMPLE_RATE,
                          ref=row.raw_text, hyp=steps[-1][2] if steps else "", word_ends=ends,
                          stable_lag=stable, first_lag=first,
                          steps=[[round(t, 2), round(c * 1000), s] for t, c, s in steps]))
        print(f"{n}/{len(df)} {row.file}", flush=True)
        if n % 50 == 0:
            save()
    save()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
