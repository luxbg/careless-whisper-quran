"""Streaming decode on whisper.cpp (Metal) for the block-causal model, same rules as eval_streaming.

Needs the patched whisper.cpp in ./whisper.cpp (encoder mask + whisper_decode_logits_from) and a ggml model
converted from `quran.export` output. Per chunk: the whole segment is re-encoded under the block-causal mask
(old frames come out identical, the padding past the audio can't leak back), then:
  step 0  one batched decoder pass over all tokens: re-check the last `look_back` tokens against the previous
          chunk's logits (rollback at the first unstable one), append the next token if all are stable;
  1..cap  one token per step on whisper.cpp's KV cache, until <|endoftext|>.
This is StreamingDecoder (greedy) with the decoder recompute replaced by a cache, exact within a chunk.

    python -m quran.stream_cpp --model models/ggml/ggml-quran-stream-24900-f16.bin --wav clip.flac
"""
import argparse
import os
import ctypes
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from quran.eval_streaming import LOOKAHEAD_SAMPLES, MAX_SAMPLES
from whisper_rt.audio import SAMPLE_RATE, SpectrogramStream

LIB_DIR = Path(os.environ.get("QS_LIB_DIR") or Path(__file__).resolve().parent.parent / "whisper.cpp/build/bin")


class CppStreamer:
    def __init__(self, model_path: str, chunk_ms: int = 300, look_back: int = 8, max_tokens: int = 8,
                 n_threads: int = 4, flash_attn: bool = False, extra_blocks: int = 1, encoder_cache: bool = True):
        self.lib = ctypes.CDLL(str(LIB_DIR / "libwhisper.dylib"), mode=ctypes.RTLD_GLOBAL)
        shim = ctypes.CDLL(str(LIB_DIR / "libqs.dylib"))
        shim.qs_init.restype = ctypes.c_void_p
        shim.qs_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        L, P, I = self.lib, ctypes.c_void_p, ctypes.c_int
        for name, res, args in [
            ("whisper_set_mel", I, [P, ctypes.POINTER(ctypes.c_float), I, I]),
            ("whisper_encode", I, [P, I, I]),
            ("whisper_set_audio_ctx", None, [P, I]),
            ("whisper_set_encoder_causal", None, [P, I, I]),
            ("whisper_encode_stream", I, [P, I, I, I, I, I]),
            ("whisper_decode_logits_from", I, [P, ctypes.POINTER(ctypes.c_int32), I, I, I, I]),
            ("whisper_get_logits", ctypes.POINTER(ctypes.c_float), [P]),
            ("whisper_n_vocab", I, [P]), ("whisper_model_n_mels", I, [P]),
            ("whisper_token_sot", I, [P]), ("whisper_token_eot", I, [P]), ("whisper_token_transcribe", I, [P]),
            ("whisper_token_not", I, [P]), ("whisper_token_lang", I, [P, I]), ("whisper_lang_id", I, [ctypes.c_char_p]),
            ("whisper_token_to_str", ctypes.c_char_p, [P, I]),
        ]:
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        self.ctx = shim.qs_init(str(model_path).encode(), int(flash_attn))
        if not self.ctx:
            raise RuntimeError(f"failed to load {model_path}")
        c = self.ctx
        self.n_vocab, self.n_mels = L.whisper_n_vocab(c), L.whisper_model_n_mels(c)
        self.eot = L.whisper_token_eot(c)
        self.prefix = [L.whisper_token_sot(c), L.whisper_token_lang(c, L.whisper_lang_id(b"ar")),
                       L.whisper_token_transcribe(c), L.whisper_token_not(c)]
        self.suppress = np.zeros(self.n_vocab, bool)
        self.suppress[self.eot + 1:] = True  # specials + timestamps; text tokens and <|endoftext|> stay
        self.chunk_ms, self.look_back, self.max_tokens, self.n_threads = chunk_ms, look_back, max_tokens, n_threads
        self.extra_blocks = extra_blocks
        self.encoder_cache = encoder_cache
        self.chunk = int(chunk_ms / 1000 * SAMPLE_RATE)
        self.reset()

    def reset(self):
        self.spec = SpectrogramStream(n_mels=self.n_mels)
        self.mel = np.zeros((self.n_mels, 0), np.float32)
        self.tokens = list(self.prefix)
        self.last_logits = {}  # position -> logits row from the previous chunk
        self.i = 0
        self.f_done = 0  # encoder frames computed so far (cache mode)
        self.wav = np.zeros(0, np.float32)

    # --- audio in -------------------------------------------------------------------------------------------
    def push(self, samples: np.ndarray):
        """Append mic samples; returns [(compute_s, text)] for each chunk that became complete."""
        self.wav = np.concatenate([self.wav, samples.astype(np.float32)])
        out = []
        while len(self.wav) >= (self.i + 1) * self.chunk + LOOKAHEAD_SAMPLES and not self.full():
            lo = 0 if self.i == 0 else self.i * self.chunk + LOOKAHEAD_SAMPLES
            out.append(self.step(self.wav[lo:(self.i + 1) * self.chunk + LOOKAHEAD_SAMPLES]))
        return out

    def full(self):
        return (self.i + 2) * self.chunk + LOOKAHEAD_SAMPLES > MAX_SAMPLES

    # --- one chunk -------------------------------------------------------------------------------------------
    def _logits(self, toks, n_past, first_logit):
        arr = (ctypes.c_int32 * len(toks))(*toks)
        if self.lib.whisper_decode_logits_from(self.ctx, arr, len(toks), n_past, self.n_threads, first_logit):
            raise RuntimeError("whisper_decode failed")
        rows = len(toks) - first_logit
        ptr = self.lib.whisper_get_logits(self.ctx)
        lg = np.ctypeslib.as_array(ptr, shape=(len(toks) * self.n_vocab,)).reshape(len(toks), self.n_vocab)[first_logit:].copy()
        lg[:, self.suppress] = -np.inf
        return lg  # rows for positions n_past+first_logit .. n_past+len(toks)-1

    def step(self, frame: np.ndarray):
        t0 = time.perf_counter()
        mel = self.spec.calc_mel_with_new_frame(torch.from_numpy(frame)).squeeze(0).numpy().astype(np.float32)
        self.mel = np.ascontiguousarray(np.concatenate([self.mel, mel], axis=1))
        n_ctx = self.mel.shape[1] // 2
        c, L = self.ctx, self.lib
        L.whisper_set_mel(c, self.mel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.mel.shape[1], self.n_mels)
        B, E = self.chunk_ms // 20, self.extra_blocks
        if self.encoder_cache:
            # recompute from the first frame whose mask reaches past what existed last time (the first E+1
            # blocks see each other; later a block sees itself and the past)
            f0 = 0 if self.f_done < B * (E + 1) else B * (self.f_done // B)
            if L.whisper_encode_stream(c, f0, n_ctx, B, E, self.n_threads):
                raise RuntimeError("whisper_encode_stream failed")
            self.f_done = n_ctx
        else:
            L.whisper_set_audio_ctx(c, n_ctx)
            L.whisper_set_encoder_causal(c, B, E)
            if L.whisper_encode(c, 0, self.n_threads):
                raise RuntimeError("whisper_encode failed")
        self.t_enc = time.perf_counter() - t0

        first_frame = self.i == 0
        self.i += 1
        toks = self.tokens
        new_logits = {}
        # step 0: all tokens in one pass, logits for the look-back window and the last position
        first = max(len(toks) - self.look_back - 2, 0)
        rows = self._logits(toks, 0, first)
        for k, r in enumerate(rows):
            new_logits[first + k] = r
        stable = True
        if not first_frame and self.last_logits:
            for p in range(max(len(toks) - self.look_back - 1, 3), len(toks) - 1):
                tok, row, prev = toks[p + 1], new_logits[p], self.last_logits.get(p)
                if prev is None:
                    continue
                if prev[tok] <= row[tok] or int(row.argmax()) == tok:
                    continue
                toks = toks[:p + 1]  # first unstable token: drop it and everything after
                stable = False
                break
        # step 0 appends only if nothing was rolled back; steps 1..cap append one token each (as in Python)
        budget = self.max_tokens + (1 if stable else 0)
        nxt = int(new_logits[len(toks) - 1].argmax())
        while nxt != self.eot and budget > 0 and len(toks) < 440:
            toks = toks + [nxt]
            budget -= 1
            if budget == 0:
                break
            row = self._logits([nxt], len(toks) - 1, 0)[0]
            new_logits[len(toks) - 1] = row
            nxt = int(row.argmax())
        self.tokens = toks
        self.last_logits = new_logits
        return time.perf_counter() - t0, self.text()

    def text(self):
        b = b"".join(self.lib.whisper_token_to_str(self.ctx, t) for t in self.tokens[len(self.prefix):])
        return b.decode("utf-8", errors="ignore").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", nargs="+", default=[])
    ap.add_argument("--tsv", help="score clips listed in a prepared TSV (wav_path, raw_text): CER + ms/chunk")
    ap.add_argument("--chunk-ms", type=int, default=300)
    ap.add_argument("--look-back", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--flash", action="store_true", help="flash attention (decoder cross-attn reads stale padding: off)")
    ap.add_argument("--no-cache", action="store_true", help="re-encode the whole segment every chunk")
    args = ap.parse_args()
    s = CppStreamer(args.model, args.chunk_ms, args.look_back, args.max_tokens, args.threads, flash_attn=args.flash,
                    encoder_cache=not args.no_cache)
    if args.tsv:
        import jiwer
        import pandas as pd
        df = pd.read_csv(args.tsv, sep="\t")
        base = Path(args.tsv).parent
        refs, hyps, ms = [], [], []
        for row in df.itertuples():
            audio, _ = sf.read(base / row.wav_path if not Path(row.wav_path).is_absolute() else row.wav_path, dtype="float32")
            s.reset()
            audio = np.pad(audio, (0, max(0, min(s.chunk + LOOKAHEAD_SAMPLES, MAX_SAMPLES - len(audio)))))
            res = []
            for k in range(0, len(audio), 320):
                res += s.push(audio[k:k + 320])
            ms += [r[0] * 1000 for r in res[1:]]  # first chunk of a clip includes one-time setup
            refs.append(" ".join(row.raw_text.split()))
            hyps.append(res[-1][1] if res else "")
        print(f"{Path(args.model).name}: {len(df)} clips  CER {jiwer.cer(refs, hyps):.2%}  WER {jiwer.wer(refs, hyps):.2%}"
              f"  ms/chunk mean {np.mean(ms):.0f} median {np.median(ms):.0f} p90 {np.percentile(ms, 90):.0f} max {max(ms):.0f}", flush=True)
    for wav in args.wav:
        audio, sr = sf.read(wav, dtype="float32")
        s.reset()
        room = MAX_SAMPLES - len(audio)
        audio = np.pad(audio, (0, max(0, min(s.chunk + LOOKAHEAD_SAMPLES, room))))
        res, enc = [], []
        for k in range(0, len(audio), 320):
            for r in s.push(audio[k:k + 320]):
                res.append(r)
                enc.append(s.t_enc * 1000)
        ms = [r[0] * 1000 for r in res]
        n = len(enc)
        print(f"  encoder ms: first third {np.mean(enc[:n // 3]):.0f}, last third {np.mean(enc[-n // 3:]):.0f};"
              f" decoder ms: first third {np.mean(np.subtract(ms, enc)[:n // 3]):.0f}, last third {np.mean(np.subtract(ms, enc)[-n // 3:]):.0f}")
        print(f"{Path(wav).name}: {len(res)} chunks, ms/chunk mean {np.mean(ms):.0f} median {np.median(ms):.0f} max {max(ms):.0f}"
              f" (chunk {args.chunk_ms} ms)\n  {res[-1][1]}", flush=True)


if __name__ == "__main__":
    main()
