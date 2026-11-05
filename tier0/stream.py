"""Tier 0 long-form streaming for the causal Quran Whisper (any length, constant cost per chunk).

The encoder has absolute positions 0..1499 (30 s), so a stream is a chain of windows. A new window is a fresh
stream (positions from 0) that starts at a word boundary of the old one and is told, through Whisper's
<|startofprev|> prompt, which words were already said. Handover:

  1. When the window is old enough, a SHADOW encoder starts at a quiet spot v a few seconds behind the live edge and
     catches up a few blocks per push (no re-encode spike).
  2. Which word precedes v is not known exactly, so every nearby word j is tried: the shadow is run on the prompt
     "words up to j" while the old window's own tokens after j are fed as the expected text (one forward pass). The
     j whose continuation the shadow reproduces (argmax agreement) is the join. No agreement -> the spot is bad
     (mid-word), pick another.
  3. Cutover: finalize words <= j, adopt the shadow encoder and the old tokens after j. Nothing is re-decoded from
     scratch, nothing overlaps, so nothing is doubled or dropped.

Text context never nears 448 (prompt <= 32 tokens + one window of tokens); audio never nears 1500 frames (hard cap
below 28 s). Per-chunk cost is bounded by the window length.

    python tier0/stream.py --mic
    python tier0/stream.py --wav clip.flac [--speed 1]
"""
import argparse
import ctypes
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from quran.streaming_io import fold_lora, load_trained  # noqa: E402  (model loading only)
from whisper_rt.audio import SpectrogramStream  # noqa: E402
from whisper_rt.tokenizer import get_tokenizer  # noqa: E402

SR = 16000
CH = 4800            # 300 ms = one block = 15 encoder frames
LOOK = 40            # samples of lookahead the streaming mel needs per block
FIRST_BLOCKS = 2     # the model was trained with 1 extra block visible to the first one


class Net:
    def __init__(self, base: Path, ckpt: Path, device: str, dtype: torch.dtype):
        m = load_trained(base, ckpt, "cpu")
        fold_lora(m)
        self.m = m.to(device=device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype
        self.enc, self.dec = self.m.encoder, self.m.decoder
        self.n_mels = self.m.dims.n_mels
        tok = get_tokenizer(True, num_languages=self.m.dims.n_vocab - 51765, language="ar", task="transcribe")
        self.tok = tok
        self.eot = tok.eot
        self.prev = tok.sot_prev
        self.sot_seq = list(tok.sot_sequence_including_notimestamps)
        self._bytes = {}
        self._extract()

    def _extract(self):
        """Raw weights with q/k/v fused, so a layer is a handful of kernels instead of Python modules."""
        lin = lambda m: (m.base_layer if hasattr(m, "base_layer") else m)
        ln = lambda m: (m.weight, m.bias)

        def qkv(a):
            q, k, v = lin(a.query), lin(a.key), lin(a.value)
            kb = k.bias if k.bias is not None else torch.zeros_like(q.bias)
            return torch.cat([q.weight, k.weight, v.weight]), torch.cat([q.bias, kb, v.bias])

        wb = lambda m: (lin(m).weight, lin(m).bias)
        self.fe = [dict(ln1=ln(b.attn_ln), qkv=qkv(b.attn), o=wb(b.attn.out), ln2=ln(b.mlp_ln),
                        f1=wb(b.mlp[0]), f2=wb(b.mlp[2]), nh=b.attn.n_head) for b in self.enc.blocks]
        self.fd = []
        for b in self.dec.blocks:
            c = b.cross_attn
            self.fd.append(dict(ln1=ln(b.attn_ln), qkv=qkv(b.attn), o=wb(b.attn.out), lnc=ln(b.cross_attn_ln),
                                cq=wb(c.query), co=wb(c.out), ln2=ln(b.mlp_ln), f1=wb(b.mlp[0]), f2=wb(b.mlp[2]),
                                nh=b.attn.n_head))
        kv = [(torch.cat([lin(b.cross_attn.key).weight, lin(b.cross_attn.value).weight]),
               torch.cat([torch.zeros_like(lin(b.cross_attn.query).bias), lin(b.cross_attn.value).bias]))
              for b in self.dec.blocks]
        self.cross_w = torch.cat([w for w, _ in kv])        # all decoder layers' K and V in one matmul
        self.cross_b = torch.cat([b for _, b in kv])
        self.wte = self.dec.token_embedding.weight

    def new_enc(self):
        return EncState(self)

    def new_cache(self):
        return DecCache(len(self.dec.blocks))

    def release(self, enc):
        pass

    def piece(self, t: int) -> bytes:
        b = self._bytes.get(t)
        if b is None:
            b = self._bytes[t] = self.tok.encoding.decode_single_token_bytes(t)
        return b

    @torch.inference_mode()
    def run(self, enc, cache, tokens):
        """Feed `tokens` at positions cache.n.. through the decoder, self-attention on `cache`, cross-attention on
        the window's encoder K/V (enc.ck/cv). Returns text logits (len(tokens), eot+1); extends the cache."""
        d = self.dec
        n, pos = len(tokens), cache.n
        x = (d.token_embedding(torch.tensor([tokens], device=self.device)) + d.positional_embedding[pos: pos + n])
        x = x.to(self.dtype)
        D = x.shape[-1]
        for i, f in enumerate(self.fd):
            nh = f["nh"]
            sp = lambda t: t.view(1, t.shape[1], nh, -1).transpose(1, 2)
            h = F.layer_norm(x, (D,), *f["ln1"])
            q, kv = F.linear(h, *f["qkv"]).split([D, 2 * D], -1)
            cache.kv[i] = kv if cache.kv[i] is None else torch.cat([cache.kv[i], kv], 1)
            k, v = cache.kv[i].split(D, -1)
            mask = None
            if n > 1:
                T = k.shape[1]
                mask = torch.arange(T, device=self.device)[None, :] <= (pos + torch.arange(n, device=self.device))[:, None]
            o = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), attn_mask=mask)
            x = x + F.linear(o.transpose(1, 2).flatten(2), *f["o"])
            h = F.linear(F.layer_norm(x, (D,), *f["lnc"]), *f["cq"])
            ck, cv = enc.ckv[i].split(D, -1)
            o = F.scaled_dot_product_attention(sp(h), sp(ck), sp(cv))
            x = x + F.linear(o.transpose(1, 2).flatten(2), *f["co"])
            h = F.layer_norm(x, (D,), *f["ln2"])
            x = x + F.linear(F.gelu(F.linear(h, *f["f1"])), *f["f2"])
        cache.n += n
        x = d.ln(x)[0]
        return (x @ self.wte.T.to(x.dtype))[:, : self.eot + 1].float()


class DecCache:
    def __init__(self, n_layers: int):
        self.kv, self.n = [None] * n_layers, 0      # per layer: keys and values side by side

    def truncate(self, n: int):
        if n < self.n:
            self.kv = [t[:, :n] for t in self.kv]
            self.n = n


class EncState:
    """One window's causal encoder: mel stream + per-layer KV cache. Blocks are 300 ms; the first call takes two
    blocks (as in training), after that one block per call attends to everything before it and itself."""

    def __init__(self, net: Net):
        self.net = net
        self.spec = SpectrogramStream(n_mels=net.n_mels)
        self.kv = [None] * len(net.enc.blocks)          # encoder self-attention K/V (fused), per layer
        self.ckv = [None] * len(net.dec.blocks)         # decoder cross-attention K/V of every encoded frame, per layer
        self.out = torch.zeros(0, net.enc.ln_post.weight.shape[0], device=net.device, dtype=net.dtype)
        self.mel_blocks = 0
        self.held = None
        self.nblocks = 0           # blocks fed to the encoder (first call counts 2)

    @property
    def frames(self):
        return self.out.shape[0]

    def avail_blocks(self, n_samples: int) -> int:
        return max(0, (n_samples - LOOK) // CH)

    def feed(self, get, n_samples: int, max_blocks: int = 99) -> int:
        """Encode up to max_blocks new blocks. get(lo, hi) -> float32 audio of this window. Returns blocks done."""
        done = 0
        while done < max_blocks and self.mel_blocks < self.avail_blocks(n_samples):
            k = self.mel_blocks
            lo, hi = (0 if k == 0 else k * CH + LOOK), (k + 1) * CH + LOOK
            mel = self.spec.calc_mel_with_new_frame(torch.from_numpy(get(lo, hi)))
            self.mel_blocks += 1
            done += 1
            if k == 0:
                self.held = mel
                continue
            if k == 1:
                mel, self.held = torch.cat([self.held, mel], -1), None
            self._encode(mel.to(self.net.device, self.net.dtype))
        return done

    @torch.inference_mode()
    @torch.inference_mode()
    def _encode(self, mel):
        net, e = self.net, self.net.enc
        x = F.gelu(e.conv2(F.gelu(e.conv1(mel)))).permute(0, 2, 1)       # (1, n, d)
        off = self.out.shape[0]
        x = (x + e.positional_embedding[off: off + x.shape[1]]).to(x.dtype)
        D = x.shape[-1]
        for i, f in enumerate(net.fe):
            nh = f["nh"]
            sp = lambda t: t.view(1, t.shape[1], nh, -1).transpose(1, 2)
            h = F.layer_norm(x, (D,), *f["ln1"])
            q, kv = F.linear(h, *f["qkv"]).split([D, 2 * D], -1)
            self.kv[i] = kv if self.kv[i] is None else torch.cat([self.kv[i], kv], 1)
            k, v = self.kv[i].split(D, -1)
            o = F.scaled_dot_product_attention(sp(q), sp(k), sp(v))
            x = x + F.linear(o.transpose(1, 2).flatten(2), *f["o"])
            h = F.layer_norm(x, (D,), *f["ln2"])
            x = x + F.linear(F.gelu(F.linear(h, *f["f1"])), *f["f2"])
        new = e.ln_post(x)
        self.out = torch.cat([self.out, new[0]], 0)
        cross = F.linear(new, net.cross_w, net.cross_b).split(2 * D, -1)     # every decoder layer's K and V at once
        for i, c in enumerate(cross):
            self.ckv[i] = c if self.ckv[i] is None else torch.cat([self.ckv[i], c], 1)
        self.nblocks += x.shape[1] // 15


class CppCache:
    """Decoder self-attention position (the K/V themselves live in the whisper.cpp context)."""

    def __init__(self):
        self.n = 0

    def truncate(self, n: int):
        self.n = min(self.n, n)


class CppEnc:
    """One whisper.cpp context as a causal-encoder window (same interface as EncState)."""

    def __init__(self, net, ctx):
        self.net, self.ctx = net, ctx
        self.spec = SpectrogramStream(n_mels=net.n_mels)
        self.mel = np.zeros((net.n_mels, 0), np.float32)
        self.mel_blocks = 0
        self.f_done = 0
        self.nblocks = 0

    @property
    def frames(self):
        return self.f_done

    def avail_blocks(self, n_samples: int) -> int:
        return max(0, (n_samples - LOOK) // CH)

    def feed(self, get, n_samples: int, max_blocks: int = 99) -> int:
        n, L, c = self.net, self.net.lib, self.ctx
        done = 0
        while done < max_blocks and self.mel_blocks < self.avail_blocks(n_samples):
            k = self.mel_blocks
            lo, hi = (0 if k == 0 else k * CH + LOOK), (k + 1) * CH + LOOK
            mel = self.spec.calc_mel_with_new_frame(torch.from_numpy(get(lo, hi))).squeeze(0).numpy().astype(np.float32)
            self.mel = np.ascontiguousarray(np.concatenate([self.mel, mel], axis=1))
            self.mel_blocks += 1
            done += 1
            if k == 0:
                continue                                  # the first two blocks are encoded together
            n_ctx = self.mel.shape[1] // 2
            L.whisper_set_mel(c, self.mel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.mel.shape[1], n.n_mels)
            f0 = 0 if self.f_done < 15 * (FIRST_BLOCKS) else 15 * (self.f_done // 15)
            if L.whisper_encode_stream(c, f0, n_ctx, 15, FIRST_BLOCKS - 1, n.threads):
                raise RuntimeError("whisper_encode_stream failed")
            self.f_done = n_ctx
            self.nblocks = n_ctx // 15
        return done


class CppNet:
    """whisper.cpp (Metal, q5_1) backend: two contexts, one for the live window and one for the shadow."""

    def __init__(self, ggml: Path, threads: int = 4, n_ctx: int = 2):
        lib_dir = Path(os.environ.get("QS_LIB_DIR") or ROOT / "whisper.cpp/build-opt/bin")
        self.lib = L = ctypes.CDLL(str(lib_dir / "libwhisper.dylib"), mode=ctypes.RTLD_GLOBAL)
        shim = ctypes.CDLL(str(lib_dir / "libqs.dylib"))
        shim.qs_init.restype = ctypes.c_void_p
        shim.qs_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        P, I, PF = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
        for name, res, args in [
            ("whisper_set_mel", I, [P, PF, I, I]),
            ("whisper_encode_stream", I, [P, I, I, I, I, I]),
            ("whisper_decode_logits_from", I, [P, ctypes.POINTER(ctypes.c_int32), I, I, I, I]),
            ("whisper_get_logits", PF, [P]),
            ("whisper_free", None, [P]),
            ("whisper_n_vocab", I, [P]), ("whisper_model_n_mels", I, [P]), ("whisper_token_eot", I, [P]),
        ]:
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        self.free = [shim.qs_init(str(ggml).encode(), 0) for _ in range(n_ctx)]   # flash attention stays off
        if not all(self.free):
            raise RuntimeError(f"failed to load {ggml}")
        self.all = list(self.free)
        import atexit
        atexit.register(lambda: [L.whisper_free(c) for c in self.all])      # Metal aborts at exit otherwise
        c = self.free[0]
        self.threads, self.n_vocab, self.n_mels = threads, L.whisper_n_vocab(c), L.whisper_model_n_mels(c)
        self.tok = get_tokenizer(True, num_languages=100, language="ar", task="transcribe")
        self.eot, self.prev = self.tok.eot, self.tok.sot_prev
        self.sot_seq = list(self.tok.sot_sequence_including_notimestamps)
        assert L.whisper_token_eot(c) == self.eot, "tokenizer / ggml vocabulary mismatch"
        self._bytes = {}

    piece = Net.piece

    def new_enc(self):
        return CppEnc(self, self.free.pop())

    def new_cache(self):
        return CppCache()

    def release(self, enc):
        if getattr(enc, "ctx", None) is not None and enc.ctx not in self.free:
            self.free.append(enc.ctx)

    def run(self, enc, cache, tokens):
        n = len(tokens)
        arr = (ctypes.c_int32 * n)(*tokens)
        if self.lib.whisper_decode_logits_from(enc.ctx, arr, n, cache.n, self.threads, 0):
            raise RuntimeError("whisper_decode failed")
        ptr = self.lib.whisper_get_logits(enc.ctx)
        lg = np.ctypeslib.as_array(ptr, shape=(n * self.n_vocab,)).reshape(n, self.n_vocab)[:, : self.eot + 1]
        cache.n += n
        return torch.from_numpy(lg.copy())


class Window:
    """Decoder state of one window: committed context (prompt) + hypothesis tokens."""

    def __init__(self, net: Net, start: int, enc: EncState, prompt, toks=None, born=None, noise=None):
        self.net, self.start, self.enc = net, start, enc
        self.noise = np.zeros(0, np.float32) if noise is None else noise   # synthetic lead-in before `start`
        self.origin = start - len(self.noise)                              # absolute sample of window sample 0
        self.prompt = list(prompt)
        self.toks = list(toks or [])
        self.born = list(born or [])    # enc.nblocks when each token last changed
        self.cache = net.new_cache()   # self-attention K/V of prefix + toks (older ones may be a little stale)

    def prefix(self):
        return ([self.net.prev] + self.prompt if self.prompt else []) + self.net.sot_seq

    def words(self):
        """[(i0, i1)] token index ranges, one per word."""
        out, i0 = [], 0
        for i, t in enumerate(self.toks):
            if i > 0 and self.net.piece(t).startswith(b" "):
                out.append((i0, i))
                i0 = i
        if self.toks:
            out.append((i0, len(self.toks)))
        return out

    def step(self, look_back: int, cap: int):
        """Re-check the last `look_back` tokens against the newest audio (rolling back at the first one the model
        no longer predicts), then greedily add up to `cap` tokens. Only those tokens go through the decoder."""
        net, c = self.net, self.cache
        pre = self.prefix()
        P, toks, born = len(pre), self.toks, self.born
        seq = pre + toks
        start = min(max(0, len(seq) - look_back - 1), c.n)
        c.truncate(start)
        rows = net.run(self.enc, c, seq[start:])          # rows[r] predicts seq[start + r + 1]
        last = rows[-1]
        for i in range(max(0, len(toks) - look_back), len(toks)):
            if int(rows[P + i - 1 - start].argmax()) != toks[i]:
                last = rows[P + i - 1 - start]
                del toks[i:], born[i:]
                c.truncate(P + i)
                break
        for n in range(cap):
            nxt = int(last.argmax())
            if nxt == net.eot or len(toks) >= 300:
                break
            toks.append(nxt)
            born.append(self.enc.nblocks)
            if n + 1 < cap:
                last = net.run(self.enc, c, [nxt])[0]


def text_of(net: Net, toks) -> str:
    return b"".join(net.piece(t) for t in toks).decode("utf-8", errors="ignore").strip()


def rms_db(x: np.ndarray, frame: int = 160) -> np.ndarray:
    n = len(x) // frame
    return 10 * np.log10(np.maximum((x[: n * frame].reshape(n, frame) ** 2).mean(1), 1e-10))


class Stream:
    def __init__(self, net: Net, shadow_start_s=15.0, keep_lo_s=6.0, keep_hi_s=11.0, hard_s=26.0,
                 prompt_tokens=32, use_prompt=True, look_back=8, cap=8, catchup=4, accept=0.85, pad_s=0.4, log=print):
        self.net, self.log = net, log
        self.p = dict(shadow_start_s=shadow_start_s, keep_lo_s=keep_lo_s, keep_hi_s=keep_hi_s, hard_s=hard_s,
                      prompt_tokens=prompt_tokens, use_prompt=use_prompt, look_back=look_back, cap=cap,
                      catchup=catchup, accept=accept, pad_s=pad_s)
        self.buf = np.zeros(0, np.float32)
        self.buf0 = 0                         # absolute sample index of buf[0]
        self.hist = []                        # finalized tokens of closed windows
        self.win = Window(net, 0, net.new_enc(), [])
        self.shadow = None                    # Window-like: (start, EncState, lead-in noise)
        self.rng = np.random.default_rng(0)
        self.failed = []                      # start samples that did not validate
        self.retry_at = 0
        self.handovers = []
        self.step_ms = []

    def close(self):
        """Give the encoder contexts back (a new Stream on the same Net needs them)."""
        self.net.release(self.win.enc)
        if self.shadow:
            self.net.release(self.shadow.enc)
            self.shadow = None

    # --- audio --------------------------------------------------------------------------------------------
    @property
    def end(self):
        return self.buf0 + len(self.buf)

    def get_from(self, origin, start, noise):
        """Audio of a window in its own coordinates: `noise` lead-in, then the stream from `start` on."""
        def get(lo, hi):
            if origin + lo >= start:
                return self.buf[origin + lo - self.buf0: origin + hi - self.buf0]
            head = noise[lo: min(hi, len(noise))]
            return np.concatenate([head, self.buf[start - self.buf0: origin + hi - self.buf0]]) if hi > len(noise) else head
        return get

    def lead_in(self, start):
        """Room noise at the level of the quiet spot, so a window starting mid-recitation still opens like a clip."""
        n = int(self.p["pad_s"] * SR)
        if n == 0:
            return np.zeros(0, np.float32)
        seg = self.buf[max(start - 1600, self.buf0) - self.buf0: start - self.buf0 + 1600]
        rms = float(np.sqrt((seg ** 2).mean())) if len(seg) else 1e-4
        return (self.rng.standard_normal(n) * rms).astype(np.float32)

    def push(self, x: np.ndarray):
        self.buf = np.concatenate([self.buf, x.astype(np.float32)])
        w, p = self.win, self.p
        t0 = time.perf_counter()
        n = w.enc.feed(self.get_from(w.origin, w.start, w.noise), self.end - w.origin)
        if n and w.enc.frames:
            w.step(p["look_back"], p["cap"])
            self.step_ms.append((time.perf_counter() - t0) * 1000)
        self.handover()
        keep = min([w.start] + ([self.shadow.start] if self.shadow else [])) - SR
        if keep - self.buf0 > 20 * SR:
            self.buf, self.buf0 = self.buf[keep - self.buf0:], keep

    # --- handover -----------------------------------------------------------------------------------------
    def age_s(self):
        return (self.end - self.win.start) / SR

    def pick_spot(self):
        """Quietest 100 ms in [now-keep_hi, now-keep_lo], away from spots that already failed."""
        p, w = self.p, self.win
        lo = max(w.start + 3 * SR, self.end - int(p["keep_hi_s"] * SR))
        hi = self.end - int(p["keep_lo_s"] * SR)
        if hi - lo < SR:
            return None
        e = rms_db(self.buf[lo - self.buf0: hi - self.buf0])
        e = np.convolve(e, np.ones(10) / 10, mode="valid")           # 100 ms mean
        for idx in np.argsort(e):
            s = lo + int(idx) * 160 + 800                            # centre of the 100 ms
            if all(abs(s - f) > int(0.8 * SR) for f in self.failed):
                return s
        return None

    def handover(self):
        p, w = self.p, self.win
        if self.shadow is None:
            if self.age_s() >= p["shadow_start_s"] and self.end >= self.retry_at:
                s = self.pick_spot()
                if s is not None:
                    self.shadow = Window(self.net, s, self.net.new_enc(), [], noise=self.lead_in(s))
            return
        sh = self.shadow
        s, enc = sh.start, sh.enc
        enc.feed(self.get_from(sh.origin, s, sh.noise), self.end - sh.origin, p["catchup"])
        if enc.mel_blocks < enc.avail_blocks(self.end - sh.origin):
            return                                                   # still catching up
        forced = self.age_s() >= p["hard_s"]
        best = self.validate(s, enc)
        if best is not None and (best[0] >= p["accept"] or forced):
            self.cut(sh, best)
        elif forced:
            self.cut(sh, None)
        elif best is not None or enc.nblocks > 0:
            if best is not None:                                     # judged and rejected
                self.failed.append(s)
                self.net.release(enc)
                self.shadow = None
                self.retry_at = self.end + SR

    def candidates(self, s):
        """Words of the current window that may end just before sample s: those that appeared within a second or
        so of it, else the last word before it (s sits in a gap)."""
        w = self.win
        t = (s - w.origin) / SR
        ends = [w.born[i1 - 1] * 0.3 - 0.2 for _, i1 in w.words()]  # when each word's last token appeared
        before = [j for j, est in enumerate(ends) if est <= t + 0.8]
        near = [j for j in before if ends[j] >= t - 1.6]
        return near or before[-1:]

    def prompt_for(self, upto_tok: int):
        """Last N tokens of finalized + window tokens before upto_tok, starting at a word."""
        if not self.p["use_prompt"]:
            return []
        seq = (self.hist + self.win.toks[:upto_tok])[-self.p["prompt_tokens"]:]
        k = next((i for i, t in enumerate(seq) if self.net.piece(t).startswith(b" ")), len(seq))
        return seq[k:]

    def validate(self, s, enc):
        """Best (score, j, prompt) over candidate words, or None when it is too early to judge."""
        w, net = self.win, self.net
        words = w.words()
        safe = len(w.toks) - 6                                       # tail tokens may still change
        best = None
        cands = self.candidates(s)
        if not cands and w.toks and (s - w.origin) / SR > w.born[-1] * 0.3:
            return None
        for j in cands:
            e = words[j][1]
            n = min(24, safe - e)
            if n < 6:
                return None
            prompt = self.prompt_for(e)
            pre = ([net.prev] + prompt if prompt else []) + net.sot_seq
            lg = net.run(enc, net.new_cache(), pre + w.toks[e: e + n])
            hit = [int(lg[len(pre) - 1 + k].argmax()) == w.toks[e + k] for k in range(n)]
            top = lg[len(pre) - 1].topk(8).indices.tolist()          # the join's first token may lose its onset
            hit[0] = hit[0] or w.toks[e] in top
            score = sum(hit) / n if hit[0] else 0.0
            if best is None or score > best[0]:
                best = (score, j, prompt)
        return best if best is not None else (0.0, -1, [])

    def cut(self, sh, best):
        w, net = self.win, self.net
        s, enc = sh.start, sh.enc
        words = w.words()
        if best is None or best[1] < 0:                              # nothing validated: hard cut
            e, prompt, score, forced = len(w.toks), self.prompt_for(len(w.toks)), 0.0, True
            toks, born = [], []
        else:
            score, j, prompt = best
            e = words[j][1]
            toks, born = w.toks[e:], [b + (w.origin - sh.origin) / CH for b in w.born[e:]]   # same moment, new clock
            forced = score < self.p["accept"]
        self.hist += w.toks[:e]
        self.handovers.append(dict(at=self.end / SR, start=s / SR, score=round(score, 2), forced=forced,
                                   dropped_tokens=len(w.toks) - e if best is None else 0,
                                   prompt=text_of(net, prompt)))
        self.handovers[-1]["word_index"] = len(text_of(net, self.hist).split())
        self.log(f"handover at {self.end / SR:6.1f}s -> window starts {s / SR:6.1f}s  agree {score:.2f}"
                 f"{'  FORCED' if forced else ''}")
        net.release(w.enc)
        self.win = Window(net, s, enc, prompt, toks, born, sh.noise)
        self.shadow = None
        self.failed = []

    # --- output -------------------------------------------------------------------------------------------
    def transcript(self, settle_blocks=2, tail_tokens=2):
        """(final text, tentative text). A token is final once it has gone unchanged for settle_blocks blocks
        (0.6 s) and is not one of the last tail_tokens: measured, the model revises almost only the tail, so this
        holds back ~2.6 tokens instead of ~6 (age >= 4 blocks) at about one changed final word per 3 minutes."""
        w, net = self.win, self.net
        n = max(0, len(w.toks) - tail_tokens)
        while n > 0 and w.enc.nblocks - w.born[n - 1] < settle_blocks:
            n -= 1
        while n < len(w.toks) and not net.piece(w.toks[n]).startswith(b" ") and n > 0:
            n -= 1                                                   # settle whole words
        return text_of(net, self.hist + w.toks[:n]), text_of(net, w.toks[n:])

    def full_text(self):
        return text_of(self.net, self.hist + self.win.toks)


def load_net(args):
    if getattr(args, "backend", "cpp") == "cpp":
        return CppNet(Path(args.ggml))
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    return Net(Path(args.base), Path(args.ckpt), args.device, dtype)


BIDI = True


def shape(text: str) -> str:
    if not BIDI:
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def run_wav(stream: Stream, path: str, speed: float, quiet: bool):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if sr != SR:
        import scipy.signal
        audio = scipy.signal.resample_poly(audio, SR, sr).astype(np.float32)
    hop = SR // 10
    t0 = time.perf_counter()
    shown = ""
    for k in range(0, len(audio), hop):
        stream.push(audio[k: k + hop])
        if speed > 0:
            wait = (k + hop) / SR / speed - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        if not quiet and k % (SR * 2) < hop:
            fin, tent = stream.transcript()
            line = shape((fin + " " + tent)[-120:])
            if line != shown:
                print(f"[{k / SR:6.1f}s] {line}", flush=True)
                shown = line
    stream.push(np.zeros(SR, np.float32))                             # flush the tail
    return audio


def run_mic(stream: Stream, device):
    import sounddevice as sd
    q = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    print("listening… Ctrl-C to stop", flush=True)
    shown = ""
    try:
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=1600, callback=cb, device=device):
            while True:
                x = q.get()
                while not q.empty():
                    x = np.concatenate([x, q.get_nowait()])
                stream.push(x)
                fin, tent = stream.transcript()
                line = shape((fin + " ‹" + tent + "›")[-100:])
                if line != shown:
                    print("\r\033[K" + line, end="", flush=True)
                    shown = line
    except KeyboardInterrupt:
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--wav", nargs="*", default=[])
    ap.add_argument("--speed", type=float, default=0, help="1 = real time, 0 = as fast as possible")
    ap.add_argument("--base", default=str(ROOT / "models/quran-turbo.pt"))
    ap.add_argument("--ckpt", default=str(ROOT / "ckpt_ep2/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt"))
    ap.add_argument("--backend", default="cpp", choices=["cpp", "torch"], help="cpp = whisper.cpp q5_1 (fast)")
    ap.add_argument("--ggml", default=str(ROOT / "models/ggml/ggml-quran-ep2-q5_1.bin"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--mic-device", default=None)
    ap.add_argument("--no-prompt", action="store_true", help="hand over without a text prompt (ablation)")
    ap.add_argument("--shadow-start", type=float, default=15.0)
    ap.add_argument("--keep-lo", type=float, default=6.0)
    ap.add_argument("--keep-hi", type=float, default=11.0)
    ap.add_argument("--hard", type=float, default=26.0)
    ap.add_argument("--pad", type=float, default=0.4, help="seconds of synthetic noise before a new window")
    ap.add_argument("--out", default=None, help="write final transcript here")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-bidi", action="store_true", help="print logical-order Arabic (terminals that do their own RTL)")
    args = ap.parse_args()
    global BIDI
    BIDI = not args.no_bidi

    net = load_net(args)
    mk = lambda: Stream(net, args.shadow_start, args.keep_lo, args.keep_hi, args.hard,
                           use_prompt=not args.no_prompt, pad_s=args.pad)
    if args.mic:
        run_mic(mk(), args.mic_device)
        return
    for path in args.wav:
        s = mk()
        run_wav(s, path, args.speed, args.quiet)
        ms = np.array(s.step_ms)
        print(f"\n{path}: {len(s.handovers)} handovers, ms/chunk mean {ms.mean():.0f} p90 {np.percentile(ms, 90):.0f}"
              f" max {ms.max():.0f}")
        print(s.full_text())
        if args.out:
            Path(args.out).write_text(s.full_text() + "\n", encoding="utf-8")
            import json
            Path(args.out).with_suffix(".json").write_text(json.dumps(s.handovers, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
