"""Streaming evaluation on prepared clips: accuracy and commit lag.

Feeds each clip chunk by chunk like a live mic (same loop as
whisper_rt.streaming_transcribe, timed per chunk) and records the hypothesis
after every chunk. Per word of the reference:
  - stable lag: time the word became correct and stayed correct in every later
    hypothesis, minus the word's aligned end (from the .wrd file). This is the
    number to compare with the app engine's commit lag (0.47 s mean on As-Saffat).
  - first lag: first time it appeared correct (a provisional display would show it).
Accuracy: WER/CER of the final hypothesis, diacritics kept.

Usage:
  python -m quran.eval_streaming --base models/quran-turbo.pt --lora runs/.../last.ckpt \
      --tsv prepared/test.tsv --limit 300 --chunk-ms 300 --device cuda --out runs/eval-300.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from whisper_rt.audio import SAMPLE_RATE, SpectrogramStream
from whisper_rt.streaming_decoding import DecodingOptions
from quran.streaming_io import load_trained

LOOKAHEAD_SAMPLES = 40 + 320  # MyStream's mel padding + 20 ms buffer on the first chunk


def stream_clip(model, audio: np.ndarray, chunk_ms: int, extra_blocks: int, beam: int, device: str):
    """[(audio_time_s, compute_s, text)] after each chunk."""
    model.reset(use_stream=True)
    options = DecodingOptions(
        language="ar", gran=chunk_ms // 20, single_frame_mel=True, without_timestamps=True,
        beam_size=beam, temperature=0.0, look_ahead_blocks=extra_blocks,
        stream_decode=True, use_kv_cache=False, use_ca_kv_cache=True,
    )
    spec = SpectrogramStream(n_mels=model.dims.n_mels)
    chunk = int(chunk_ms / 1000 * SAMPLE_RATE)
    wav = np.pad(audio, (0, chunk + LOOKAHEAD_SAMPLES))  # flush: one chunk of silence after the clip
    steps = []
    for i in range(len(wav) // chunk):
        lo = 0 if i == 0 else i * chunk + LOOKAHEAD_SAMPLES
        frame = wav[lo:(i + 1) * chunk + LOOKAHEAD_SAMPLES]
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        mel = spec.calc_mel_with_new_frame(torch.from_numpy(frame).to(device))
        result = model.decode(mel.squeeze(0), options)
        if device == "cuda":
            torch.cuda.synchronize()
        steps.append(((i + 1) * chunk / SAMPLE_RATE, time.perf_counter() - t0, result.text.strip()))
    return steps


def word_lags(steps, ref_words, word_ends):
    stable, first = [None] * len(ref_words), [None] * len(ref_words)
    hyps = [s[2].split() for s in steps]
    for i, ref in enumerate(ref_words):
        ok = [len(h) > i and h[i] == ref for h in hyps]
        if any(ok):
            first[i] = steps[ok.index(True)][0] - word_ends[i]
        if ok and ok[-1]:
            k = len(ok) - 1
            while k > 0 and ok[k - 1]:
                k -= 1
            stable[i] = steps[k][0] - word_ends[i]
    return stable, first


def read_word_ends(wrd_path: str):
    return [int(line.split()[1]) / SAMPLE_RATE for line in open(wrd_path, encoding="utf-8") if line.strip()]


def summarize(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    v.sort()
    return {"mean": round(statistics.mean(v), 3), "median": round(v[len(v) // 2], 3),
            "p90": round(v[int(len(v) * 0.9)], 3), "n": len(v)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None, help="training checkpoint; omit for the untrained baseline")
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--chunk-ms", type=int, nargs="+", default=[300])
    ap.add_argument("--extra-blocks", type=int, default=1, help="initial look-ahead chunks before the first decode")
    ap.add_argument("--beam", type=int, default=0, help="0 = greedy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    model = load_trained(args.base, args.lora, args.device)
    df = pd.read_csv(args.tsv, sep="\t")
    df = df.sample(n=min(args.limit, len(df)), random_state=0) if args.limit else df

    report = {"base": str(args.base), "lora": str(args.lora), "tsv": str(args.tsv), "clips": len(df), "results": {}}
    for chunk_ms in args.chunk_ms:
        refs, hyps, stable_all, first_all, compute, audio_s = [], [], [], [], [], 0.0
        for row in df.itertuples():
            audio, sr = sf.read(row.wav_path, dtype="float32")
            assert sr == SAMPLE_RATE
            steps = stream_clip(model, audio, chunk_ms, args.extra_blocks, args.beam, args.device)
            ref_words = row.raw_text.split()
            stable, first = word_lags(steps, ref_words, read_word_ends(row.tg_path))
            refs.append(" ".join(ref_words))
            hyps.append(steps[-1][2] if steps else "")
            stable_all += stable
            first_all += first
            compute += [s[1] for s in steps]
            audio_s += len(audio) / SAMPLE_RATE
        res = {
            "wer": round(jiwer.wer(refs, hyps), 4),
            "cer": round(jiwer.cer(refs, hyps), 4),
            "stable_lag_s": summarize(stable_all),
            "first_lag_s": summarize(first_all),
            "words_never_stable": sum(x is None for x in stable_all),
            "words_total": len(stable_all),
            "chunk_compute_ms": summarize([c * 1000 for c in compute]),
            "rtf": round(sum(compute) / audio_s, 4),
            "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:5]],
        }
        report["results"][str(chunk_ms)] = res
        print(json.dumps({chunk_ms: {k: v for k, v in res.items() if k != "examples"}}, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
