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
import difflib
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
from quran.scoring import collapse, score
from quran.streaming_io import load_trained

LOOKAHEAD_SAMPLES = 40 + 320  # MyStream's mel padding + 20 ms buffer on the first chunk
MAX_SAMPLES = 30 * SAMPLE_RATE - 2 * 160  # stay under DecodingOptions.maximal_seconds_context (3000 mel frames)


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def stream_clip(model, audio: np.ndarray, chunk_ms: int, extra_blocks: int, beam: int, device: str,
                look_back: int = 2, max_tokens: int = 0, no_repeat: int = 0, trace: list = None, use_kv_cache: bool = False):
    """[(audio_time_s, compute_s, text)] after each chunk. `trace` (optional) gets each chunk's raw token ids."""
    model.reset(use_stream=True)
    options = DecodingOptions(
        language="ar", gran=chunk_ms // 20, single_frame_mel=True, without_timestamps=True,
        beam_size=beam, temperature=0.0, look_ahead_blocks=extra_blocks,
        stream_decode=True, use_kv_cache=use_kv_cache, use_ca_kv_cache=True,
        n_tokens_look_back=look_back, max_tokens_per_chunk=max_tokens, no_repeat_ngram=no_repeat,
    )
    spec = SpectrogramStream(n_mels=model.dims.n_mels)
    chunk = int(chunk_ms / 1000 * SAMPLE_RATE)
    # flush with one chunk of silence, but never past the 30 s window: the decoder resets its
    # context at 3000 mel frames and a 30 s clip used to lose its whole transcript there
    room = MAX_SAMPLES - len(audio)
    wav = np.pad(audio, (0, max(0, min(chunk + LOOKAHEAD_SAMPLES, room))))
    steps = []
    for i in range(len(wav) // chunk):
        lo = 0 if i == 0 else i * chunk + LOOKAHEAD_SAMPLES
        frame = wav[lo:(i + 1) * chunk + LOOKAHEAD_SAMPLES]
        sync(device)
        t0 = time.perf_counter()
        mel = spec.calc_mel_with_new_frame(torch.from_numpy(frame).to(device)).to(model.dims_dtype if hasattr(model, "dims_dtype") else next(model.parameters()).dtype)
        result = model.decode(mel.squeeze(0), options)
        sync(device)
        if trace is not None:
            trace.append(list(result.tokens[0] if result.tokens and isinstance(result.tokens[0], list) else result.tokens))
        steps.append(((i + 1) * chunk / SAMPLE_RATE, time.perf_counter() - t0, result.text.strip()))
    return steps


def collapse_restarts(hyp: str, ref: str, min_words: int = 2):
    """Drop the first copy of an immediately repeated span of >= min_words words when the
    reference doesn't have that repeat (legacy, kept for comparison with old reports; see
    quran.scoring for the fuzzy, audio-confirmed version). Reciters stop and restart a few words back; the
    reference is the ayah text, which has no repeat, so a correct transcript was scored as
    insertions. Returns (text, number of spans dropped)."""
    h, padded_ref = hyp.split(), f" {ref} "
    dropped, i = 0, 0
    while i < len(h):
        for k in range((len(h) - i) // 2, min_words - 1, -1):
            if h[i:i + k] == h[i + k:i + 2 * k] and f" {' '.join(h[i:i + 2 * k])} " not in padded_ref:
                del h[i:i + k]
                dropped += 1
                break
        else:
            i += 1
    return " ".join(h), dropped


def restart_tolerant(refs, hyps):
    collapsed = [collapse_restarts(h, r) for r, h in zip(refs, hyps)]
    hyps_c = [c[0] for c in collapsed]
    return {"wer": round(jiwer.wer(refs, hyps_c), 4), "cer": round(jiwer.cer(refs, hyps_c), 4),
            "clips_with_restarts": sum(c[1] > 0 for c in collapsed)}


def matched_ref_words(ref_words, hyp_words):
    """Indices of reference words that an edit-distance alignment pairs with an identical
    hypothesis word. Position-by-position comparison counted every word after one
    insertion (e.g. a repeated phrase) as wrong."""
    sm = difflib.SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
    return {blk.a + k for blk in sm.get_matching_blocks() for k in range(blk.size)}


def word_lags(steps, ref_words, word_ends):
    stable, first = [None] * len(ref_words), [None] * len(ref_words)
    matched = [matched_ref_words(ref_words, s[2].split()) for s in steps]
    for i, ref in enumerate(ref_words):
        ok = [i in m for m in matched]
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
    ap.add_argument("--progress-every", type=int, default=10, help="print running progress every N clips")
    ap.add_argument("--look-back", type=int, default=2, help="tokens re-checked for stability each chunk (upstream 2)")
    ap.add_argument("--max-tokens", type=int, default=0, help="cap new tokens per chunk (0 = upstream, ~28)")
    ap.add_argument("--no-repeat", type=int, default=0, help="ban repeated n-grams of this many tokens (0 = off)")
    ap.add_argument("--fc-model-dir", type=Path, default=None,
                    help="FastConformer ONNX dir: confirms reciter restarts from the audio (quran.scoring)")
    args = ap.parse_args()

    fc = None
    if args.fc_model_dir:
        from quran.align import FastConformerAligner
        fc = FastConformerAligner(args.fc_model_dir, threads=4)
    model = load_trained(args.base, args.lora, args.device)
    df = pd.read_csv(args.tsv, sep="\t")
    df = df.sample(n=min(args.limit, len(df)), random_state=0) if args.limit else df

    report = {"base": str(args.base), "lora": str(args.lora), "tsv": str(args.tsv), "clips": len(df),
              "decode": {"look_back": args.look_back, "max_tokens": args.max_tokens, "no_repeat": args.no_repeat}, "results": {}}
    for chunk_ms in args.chunk_ms:
        refs, hyps, wavs, audio_texts, stable_all, first_all, compute, audio_s = [], [], [], [], [], [], 0.0
        t_start = time.time()
        for n, row in enumerate(df.itertuples(), 1):
            audio, sr = sf.read(row.wav_path, dtype="float32")
            assert sr == SAMPLE_RATE
            steps = stream_clip(model, audio, chunk_ms, args.extra_blocks, args.beam, args.device,
                                args.look_back, args.max_tokens, args.no_repeat)
            ref_words = row.raw_text.split()
            stable, first = word_lags(steps, ref_words, read_word_ends(row.tg_path))
            refs.append(" ".join(ref_words))
            hyps.append(steps[-1][2] if steps else "")
            wavs.append(row.wav_path)
            audio_texts.append(fc.transcribe(audio) if fc and collapse(hyps[-1], refs[-1])[1] else ("" if fc else None))
            stable_all += stable
            first_all += first
            compute += [s[1] for s in steps]
            audio_s += len(audio) / SAMPLE_RATE
            if n % args.progress_every == 0 or n == len(df):
                elapsed = time.time() - t_start
                lags = [x for x in stable_all if x is not None]
                print(f"[{chunk_ms} ms] {n}/{len(df)} clips  {elapsed / 60:.1f} min  "
                      f"eta {elapsed / n * (len(df) - n) / 60:.1f} min  cer {jiwer.cer(refs, hyps):.4f}  "
                      f"stable lag mean {statistics.mean(lags) if lags else float('nan'):.3f} s", flush=True)
        res = {
            "wer": round(jiwer.wer(refs, hyps), 4),
            "cer": round(jiwer.cer(refs, hyps), 4),
            "restart_tolerant": restart_tolerant(refs, hyps),
            "scoring": {k: v for k, v in score(refs, hyps, audio_texts if fc else None).items() if k != "per_clip"},
            "stable_lag_s": summarize(stable_all),
            "first_lag_s": summarize(first_all),
            "words_never_stable": sum(x is None for x in stable_all),
            "words_total": len(stable_all),
            "chunk_compute_ms": summarize([c * 1000 for c in compute]),
            "rtf": round(sum(compute) / audio_s, 4),
            "clips": [{"wav": w, "cer": round(jiwer.cer(r, h), 4), "ref": r, "hyp": h} for w, r, h in zip(wavs, refs, hyps)],
        }
        report["results"][str(chunk_ms)] = res
        print(json.dumps({chunk_ms: {k: v for k, v in res.items() if k != "clips"}}, ensure_ascii=False), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
