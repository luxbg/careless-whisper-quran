"""Rolling-window lab: the Furqan rolling-window ASR (Quran/ASR/RollingStreamingASR.swift), same rules step for step,
on whisper.cpp, with a web page that shows everything it decides (energy, local floor, pauses, boundaries, window
restarts, cuts and why, per-window text) and lets you change its parameters live.

    python -m quran.rolling_lab                 # then open http://localhost:8770
    python -m quran.rolling_lab --ggml models/ggml/ggml-quran-stream-ep1-17360-f16.bin

Audio: the browser microphone, or replay of a file (sessions saved here, the app's last session, any wav/m4a) at
1x / 4x / as fast as it decodes. Every mic session is saved under runs-live/rolling-lab/ (wav + events) so it can
be replayed with other parameters.

Rules (agreed, tested offline in rolling_smoke.py):
  window grows from its start to ~29 s; every pause (>= min_pause_ms of frames within quiet_db of the 5th percentile
  of the last floor_s seconds, still quiet pause_tail_ms later) at a chunk end is the window's latest boundary;
  cut only when needed, always at the LAST boundary: window full; stall (no new text for stall_s while speech goes
  on); window text is just a muqatta'at. Commit = window decode up to the boundary + one chunk of silence (from a
  saved decoder state, as the app does). No boundary when full: quietest 200 ms in [20 s, hard_s], next window
  starts overlap_s earlier, joined by join_overlap. A window with no text yet at a boundary moves its start there.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import queue
import subprocess
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import io
import numpy as np
import soundfile as sf

from quran.eval_streaming import LOOKAHEAD_SAMPLES
from quran.stream_cpp import CppStreamer

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name("rolling_lab.html")
FONT = Path.home() / "Library/Fonts/UthmanicHafs_V22.ttf"
SESSIONS = ROOT / "runs-live/rolling-lab"
SR, HOP, FL = 16000, 160, 400
POOL = ThreadPoolExecutor(1)

DEFAULTS = dict(quiet_db=4.0, floor_s=10.0, min_pause_ms=300, pause_tail_ms=50, hard_s=28.8, stall_s=6.0,
                overlap_s=2.0, min_boundary_s=1.0, restart_on_empty=True, drop_muqattaat=True, shadow=True, rebase=True, soft_cut_s=20.0)


# --- text (StreamingText.skeleton / RollingStreamingASR text helpers) ------------------------------------------
def skel(w: str) -> str:
    out = []
    for ch in w:
        o = ord(ch)
        if 0x0610 <= o <= 0x061A or 0x064B <= o <= 0x065F or o == 0x0670 or 0x06D6 <= o <= 0x06ED or o == 0x0640:
            continue
        out.append("ا" if ch in "ءآأؤإئٱ" else "ت" if ch == "ة" else ch)
    return "".join(out).strip()


MUQ = {skel(w) for w in "الميم الم المص الر المر كهيعص طه طسم طس يس ص حم عسق ق ن".split()}
BASMALA_END = "الرحيم"


def is_muq(text: str) -> bool:
    w = [skel(x) for x in text.split()]
    return bool(w) and all(x in MUQ for x in w)


def join_clusters(word: str, n: int) -> str:
    """First n letters of word with their marks."""
    out, k = [], 0
    for ch in word:
        if not (0x0610 <= ord(ch) <= 0x061A or 0x064B <= ord(ch) <= 0x065F or ord(ch) == 0x0670 or 0x06D6 <= ord(ch) <= 0x06ED):
            if k == n:
                break
            k += 1
        out.append(ch)
    return "".join(out)


QURAN_WORDS = {skel(w) for line in (ROOT / "quran/assets/quran-simple-everyayah.txt").read_text(encoding="utf-8").splitlines()
               if line[:1].isdigit() for w in line.split("|", 2)[2].split()}

# muqatta'at the model glues onto the next word ("المالمذَلِكَ"); الر is left out (الرحمن)
GLUED = sorted({skel(w) for w in "الم المص المر كهيعص طسم طس يس حم عسق".split()}, key=len, reverse=True)


def drop_muqattaat(words):
    """Over the whole transcript: drop muqatta'at where a surah opens (transcript start, after the basmala), also
    glued onto the basmala or onto the next word. Not elsewhere: الم is also ألم, a window can start at المؤمنين."""
    out, opening = [], True
    for w in words:
        sk = skel(w)
        if opening and sk in MUQ:
            continue
        if opening and sk not in QURAN_WORDS:   # a real word (المفلحون) is never cut
            k, stripped = 0, True
            while stripped:
                stripped = False
                for m in GLUED:
                    if sk.startswith(m, k) and len(sk) > k + len(m):
                        k += len(m)
                        stripped = True
                        break
            if k and sk[k:] in QURAN_WORDS:
                w, sk = w[len(join_clusters(w, k)):], sk[k:]
        if sk.startswith(BASMALA_END) and sk[len(BASMALA_END):] in MUQ:
            out.append(join_clusters(w, len(BASMALA_END)))
            opening = True
            continue
        out.append(w)
        opening = sk == BASMALA_END
    return out


def _sim(a, b):
    import difflib
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def join_overlap(head, new, settled=True, window=6):
    """live_mic.join_overlap, but inner pairs need sim >= 0.8 (as in the app)."""
    if not head:
        return list(new)
    base = max(0, len(head) - window)
    a, b = [skel(w) for w in head[base:]], [skel(w) for w in new[:window]]
    best = [[(0.0, None)] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cand = max(best[i - 1][j], best[i][j - 1], key=lambda t: t[0])
            sim = _sim(a[i - 1], b[j - 1])
            if sim >= (0.6 if i == len(a) or j == 1 else 0.8) and best[i - 1][j - 1][0] + sim > cand[0]:
                cand = (best[i - 1][j - 1][0] + sim, (i - 1, j - 1))
            best[i][j] = cand
    pair = best[-1][-1][1]
    if pair is None:
        return head + new if settled else list(head)
    i, j = pair
    word = head[base + i]
    if base + i == len(head) - 1:
        word = max(word, new[j], key=lambda w: (len(skel(w)), len(w)))
    return head[:base + i] + [word] + new[j + 1:]


# --- decoder state copies (CausalWhisperStream.copy) ------------------------------------------------------------
def snapshot(s: CppStreamer):
    return dict(spec=copy.deepcopy(s.spec), mel=s.mel, tokens=list(s.tokens), last_logits=dict(s.last_logits),
                i=s.i, f_done=s.f_done, wav=s.wav, tok_chunk=list(s.tok_chunk))


def restore(s: CppStreamer, d):
    s.spec, s.mel, s.tokens, s.last_logits = copy.deepcopy(d["spec"]), d["mel"], list(d["tokens"]), dict(d["last_logits"])
    s.i, s.f_done, s.wav, s.tok_chunk = d["i"], d["f_done"], d["wav"], list(d["tok_chunk"])


def spush(s: CppStreamer, x):
    """push + chunk index of each token (as CausalWhisperStream.tokenChunk), for rebase."""
    old = s.tokens
    res = s.push(x)
    k = 0
    while k < min(len(old), len(s.tokens)) and old[k] == s.tokens[k]:
        k += 1
    s.tok_chunk = s.tok_chunk[:k] + [s.i] * (len(s.tokens) - k)
    return res


def _starts_word(s, t):
    return s.lib.whisper_token_to_str(s.ctx, t).startswith(b" ")


def _text(s, toks):
    return b"".join(s.lib.whisper_token_to_str(s.ctx, t) for t in toks if t < s.eot).decode("utf-8", errors="ignore").strip()


def rebase(s: CppStreamer, target: int, margin: int = 1):
    """CausalWhisperStream.rebase: drop the window's audio up to about chunk `target`, re-encode what is kept in
    one pass (positions from 0) and keep the tokens already decoded from it, cut at a word start. Returns
    (samples dropped, words before the cut) or None when no word starts near the target."""
    import ctypes
    import torch
    P = len(s.prefix)
    cut = None
    for d in range(target, max(target - 6, margin + 1) - 1, -1):
        i = next((i for i in range(P, len(s.tokens)) if s.tok_chunk[i] > d and s.tokens[i] < s.eot), None)
        if i is not None and _starts_word(s, s.tokens[i]):
            cut = (d - margin, i)
            break
    if cut is None:
        return None
    drop, first = cut
    x = drop * s.chunk
    before = _text(s, s.tokens[P:first]).split()
    kept, kept_c = list(s.tokens[first:]), list(s.tok_chunk[first:])
    end = next((k for k in range(1, len(kept)) if _starts_word(s, kept[k])), len(kept))
    word = _text(s, kept[:end])                  # first kept word loses its leading space, as in a fresh stream
    buf = (ctypes.c_int32 * 64)()
    s.lib.whisper_tokenize.restype = ctypes.c_int
    s.lib.whisper_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    n = s.lib.whisper_tokenize(s.ctx, word.encode(), buf, 64)
    if n > 0:
        kept[:end], kept_c[:end] = list(buf[:n]), [kept_c[0]] * n
    s.wav = s.wav[x:]
    s.i -= drop
    s.tokens = list(s.prefix) + kept
    s.tok_chunk = [0] * P + [c - drop for c in kept_c]
    from whisper_rt.audio import SpectrogramStream
    s.spec = SpectrogramStream(n_mels=s.n_mels)
    mels = []
    for k in range(s.i):
        lo = 0 if k == 0 else k * s.chunk + LOOKAHEAD_SAMPLES
        mels.append(s.spec.calc_mel_with_new_frame(torch.from_numpy(s.wav[lo:(k + 1) * s.chunk + LOOKAHEAD_SAMPLES])).squeeze(0).numpy().astype(np.float32))
    s.mel = np.ascontiguousarray(np.concatenate(mels, axis=1))
    n_ctx = s.mel.shape[1] // 2
    s.lib.whisper_set_mel(s.ctx, s.mel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), s.mel.shape[1], s.n_mels)
    if s.lib.whisper_encode_stream(s.ctx, 0, n_ctx, s.chunk_ms // 20, s.extra_blocks, s.n_threads):
        raise RuntimeError("rebase encode failed")
    s.f_done = n_ctx
    first_l = max(len(s.tokens) - s.look_back - 2, 0)
    rows = s._logits(s.tokens, 0, first_l)
    s.last_logits = {first_l + k: r for k, r in enumerate(rows)}
    return x, before


# --- engine -------------------------------------------------------------------------------------------------------
class Rolling:
    """`s` decodes the window. `sh` (shadow) decodes the next window ahead of time: it restarts at every new
    boundary and is fed the same chunks, so at a cut (always at the last boundary) it takes over already caught up:
    no re-decode of the tail, the transcript never rewinds."""
    def __init__(self, s: CppStreamer, sh: CppStreamer, params: dict, emit):
        self.s, self.sh, self.p, self.emit = s, sh, params, emit
        self.sh_on, self.sh_fed, self.sh_text, self.sh_changed = False, 0, "", 0
        self.boundary_new = False
        self.bounds, self.sh_base = [], 0   # confirmed boundaries of this window, oldest first
        self.cand = None                # (fed, snapshot, quiet-run start frame) waiting for its pause to last
        self.chunk = s.chunk
        self.audio = np.zeros(SR * 60, np.float32)
        self.n = 0                      # samples received
        self.db, self.loc = [], []
        self.start, self.fed, self.active = 0, 0, False
        self.last_text, self.changed_at = "", 0
        self.boundary = None            # (fed, snapshot)
        self.boundaries = 0
        self.join_next, self.win = False, 0
        self.pause_flush, self.in_pause_since = None, None
        self.finished, self.windows = [], []
        self.chunks, self.ms = 0, 0.0

    # energy
    def add(self, x: np.ndarray):
        if self.n + len(x) > len(self.audio):
            self.audio = np.concatenate([self.audio, np.zeros(max(len(x), len(self.audio)), np.float32)])
        self.audio[self.n:self.n + len(x)] = x
        self.n += len(x)
        f = len(self.db)
        ff = int(self.p["floor_s"] * 100)
        while f * HOP + FL <= self.n:
            fr = self.audio[f * HOP:f * HOP + FL]
            self.db.append(float(10 * np.log10(np.mean(fr * fr) + 1e-10)))
            if f % 10 == 0 or not self.loc:
                self.loc.append(float(np.percentile(self.db[max(0, f - ff):f + 1], 5)))
            else:
                self.loc.append(self.loc[-1])
            f += 1

    def quiet(self, f):
        if f < 0 or f + 2 >= len(self.db):
            return None
        q = self.p["quiet_db"]
        return sum(self.db[k] < self.loc[k] + q for k in range(max(0, f - 2), f + 3)) >= 3

    def is_boundary(self, t):
        f = t // HOP
        back, ahead = int(self.p["min_pause_ms"]) // 10, int(self.p["pause_tail_ms"]) // 10
        if self.quiet(f + ahead) is None:
            return None
        return all(self.quiet(k) is True for k in range(f - back, f + ahead + 1))

    # decode
    def flush(self, snap):
        """Words of a saved state after one chunk of silence; the live state is restored after."""
        live = snapshot(self.s)
        restore(self.s, snap)
        self.s.push(np.zeros(self.chunk + LOOKAHEAD_SAMPLES, np.float32))
        text = self.s.text()
        restore(self.s, live)
        self.chunks += 2
        return text.split()

    def ev(self, etype, **kw):
        self.emit({"t": round((self.start + self.fed) / SR, 2), "type": etype, "win": self.win, **kw})

    def restart(self):
        self.sh_on, self.cand, self.bounds = False, None, []
        self.active, self.fed, self.last_text, self.changed_at, self.boundary, self.boundaries = False, 0, "", 0, None, 0
        self.pause_flush = self.in_pause_since = None

    def in_pause(self, t):
        """Point t (global sample) is inside quiet: 50 ms before, pause_tail_ms after. None until known."""
        f, ahead = t // HOP, int(self.p["pause_tail_ms"]) // 10
        if self.quiet(f + ahead) is None:
            return None
        return all(self.quiet(k) is True for k in range(f - 5, f + ahead + 1))

    def run_len_ms(self, f0):
        """Length so far of the quiet run that started at frame f0, and whether it has ended."""
        f = f0
        while True:
            q = self.quiet(f)
            if q is None:
                return (f - f0) * 10, False
            if not q:
                return (f - f0) * 10, True
            f += 1

    def check_candidate(self):
        """A chunk point inside quiet becomes the boundary once its pause has lasted min_pause_ms."""
        c = self.cand
        if c is None:
            return
        ms, ended = self.run_len_ms(c[2])
        if ms >= self.p["min_pause_ms"]:
            self.cand = None
            self.confirm(c)
        elif ended:
            self.cand = None

    def confirm(self, c):
        p = self.p
        fed_c, snap, _ = c
        if not snap["tokens"][len(self.s.prefix):] and p["restart_on_empty"]:
            self.ev("restart", why="no text yet at a pause", dropped_s=round(fed_c / SR, 2))
            self.start += fed_c
            self.restart()
            return
        if self.in_pause_since is None:          # first boundary of this pause: settle the text (one flush)
            self.in_pause_since = fed_c
            words = self.flush(snap)
            self.pause_flush = (fed_c, words)
            self.ev("pause", words=len(words), at=round((self.start + fed_c) / SR, 2))
        # later points of the same pause hold only silence: same text, the cut reuses it (no decode at the cut)
        self.boundary = (fed_c, snap, self.pause_flush[1] if self.pause_flush else None)
        if self.bounds and self.bounds[-1]["words"] is not None and self.bounds[-1]["words"] == self.boundary[2]:
            self.bounds[-1].update(b=self.boundary)  # same pause: move to its latest point
        else:
            self.bounds.append(dict(b=self.boundary, words=self.boundary[2], valid=False))
        self.boundary_new = True
        self.boundaries += 1
        if p["shadow"]:                          # the next window would start here: start decoding it now
            self.start_shadow(fed_c)

    def start_shadow(self, base):
        self.sh.reset()
        self.sh.tok_chunk = [0] * len(self.sh.prefix)
        self.sh_on, self.sh_base, self.sh_fed, self.sh_text, self.sh_changed = True, base, 0, "", 0

    def shadow_advance(self, target, max_chunks):
        """Feed the shadow its next chunks (from its base), at most max_chunks, up to `target` samples."""
        out = []
        while self.sh_fed < target and len(out) < max_chunks:
            a = self.start + self.sh_base + self.sh_fed
            out += spush(self.sh, self.audio[a:a + self.chunk])
            self.sh_fed += self.chunk
            if self.sh.text() != self.sh_text:
                self.sh_text, self.sh_changed = self.sh.text(), self.sh_fed
        return out

    def validate(self):
        """A boundary inside a word (a stop on a qalqala letter: زُخْرُفَ الْقَ|ـوْلِ) looks like a pause. The main
        window keeps decoding past it: if the word the boundary ends on has grown (الق -> القول), drop the boundary
        and fall back to the one before (its shadow restarts there and catches up in the background)."""
        while self.bounds:
            bd = self.bounds[-1]
            if bd["valid"] or not bd["words"]:
                return
            W, M = [skel(w) for w in bd["words"]], [skel(w) for w in self.last_text.split()]
            k = len(W)
            if len(M) <= k:
                return                           # not decoded past it yet
            if M[k - 1] == W[k - 1] or not (M[k - 1].startswith(W[k - 1]) and len(M[k - 1]) > len(W[k - 1])):
                bd["valid"] = True
                return
            self.bounds.pop()
            self.ev("reject", why=f"boundary inside a word: {bd['words'][-1]} -> {self.last_text.split()[k - 1]}",
                    at=round((self.start + bd["b"][0]) / SR, 2))
            self.boundary = self.bounds[-1]["b"] if self.bounds else None
            if self.boundary and self.p["shadow"]:
                self.start_shadow(self.boundary[0])
            elif not self.boundary:
                self.sh_on = False

    def step(self):
        """Feed one chunk if the pause decision for its end is known. False when waiting for audio."""
        p, ch = self.p, self.chunk
        t = self.start + self.fed + ch
        quiet_now = self.in_pause(t)
        if quiet_now is None:
            return False
        if not self.active:
            self.s.reset()
            self.s.tok_chunk = [0] * len(self.s.prefix)
            self.active = True
            self.win += 1
            self.ev("window", start=round(self.start / SR, 2))
        x = self.audio[self.start + self.fed:t]
        # shadow on its own model, in parallel; up to 3 chunks per step while it catches up
        fut = POOL.submit(self.shadow_advance, self.fed + ch - self.sh_base, 3) if self.sh_on else None
        res = spush(self.s, x)
        self.fed += ch
        self.chunks += len(res)
        ms = res[-1][0] * 1000 if res else 0
        if fut:
            r2 = fut.result()
            self.chunks += len(r2)
            ms = max(ms, r2[-1][0] * 1000 if r2 else 0)
        if res:
            self.ms = ms
        text = self.s.text()
        if text != self.last_text:
            self.last_text, self.changed_at, self.pause_flush, self.in_pause_since = text, self.fed, None, None
            self.validate()
        if not quiet_now:
            self.in_pause_since = None
        self.boundary_new = False
        self.check_candidate()
        if quiet_now and self.fed > p["min_boundary_s"] * SR:
            f = t // HOP
            while self.quiet(f - 1):             # start of this quiet run
                f -= 1
            self.cand = (self.fed, snapshot(self.s), f)
            self.check_candidate()
        if not self.active:                      # restarted on an empty window
            return True
        b = self.boundary
        if b and is_muq(self.last_text) and b[0] > self.changed_at:
            self.cut(b, "muqatta'at")
        elif b and self.fed - self.changed_at > p["stall_s"] * SR and not quiet_now:
            self.cut(b, f"stall {(self.fed - self.changed_at) / SR:.0f}s")
        elif (b and b[2] is not None and not self.boundary_new and quiet_now and self.fed - b[0] <= ch
              and p["soft_cut_s"] and self.fed >= p["soft_cut_s"] * SR):
            # a chunk after the pause was settled, still inside it: the cut costs nothing and falls in silence
            self.cut(b, f"soft: window {self.fed / SR:.0f}s, fresh pause")
        elif self.fed >= p["hard_s"] * SR:
            if b:
                self.cut(b, f"full, boundary {(self.fed - b[0]) / SR:.1f}s back")
            else:
                self.cut_dip()
        return True

    def cut(self, b, kind):
        t0 = time.perf_counter()
        ready = self.sh_on and self.sh_base == b[0] and self.fed - b[0] - self.sh_fed <= 2 * self.chunk
        if not ready and self.p["rebase"]:
            # shadow not there (or far behind): keep the main window's words after the boundary, re-encode once
            r = rebase(self.s, b[0] // self.chunk, margin=0)
            if r is not None:
                x, before = r
                self.commit(before, kind + " · rebase", self.start + x, time.perf_counter() - t0)
                self.start += x
                self.fed -= x
                self.changed_at = max(0, self.changed_at - x)
                self.sh_on, self.cand, self.boundary, self.boundaries, self.bounds = False, None, None, 0, []
                self.pause_flush = self.in_pause_since = None
                self.last_text = self.s.text()
                self.win += 1
                self.ev("window", start=round(self.start / SR, 2), handover=True, rebase=True)
                return
        raw = b[2] if b[2] is not None else self.flush(b[1])
        self.commit(raw, kind, self.start + b[0], time.perf_counter() - t0)
        if ready:
            self.shadow_advance(self.fed - b[0], 10 ** 6)   # the last chunk or two (before start moves)
        self.start += b[0]
        if ready:
            # seamless handover: the shadow already decoded [boundary, now]
            fed, text, changed = self.sh_fed, self.sh_text, self.sh_changed
            self.s, self.sh = self.sh, self.s
            self.restart()
            self.active, self.fed, self.last_text, self.changed_at = True, fed, text, changed
            self.win += 1
            self.ev("window", start=round(self.start / SR, 2), handover=True)
        else:
            self.restart()

    def cut_dip(self):
        t0 = time.perf_counter()
        f0, f1 = (self.start + 20 * SR) // HOP, (self.start + int(self.p["hard_s"] * SR)) // HOP
        db = np.array(self.db)
        sm = np.convolve(db, np.ones(20) / 20, mode="same")
        best = f0 + int(np.argmin(sm[f0:f1]))
        end = best * HOP
        if self.p["rebase"]:
            r = rebase(self.s, (end - self.start) // self.chunk)
            if r is not None:
                # keep decoding: the words after the cut stay, the audio is re-encoded once with positions from 0
                x, before = r
                self.commit(before, "no pause: rebase", self.start + x, time.perf_counter() - t0)
                self.start += x
                self.fed -= x
                self.changed_at = max(0, self.changed_at - x)
                self.sh_on, self.cand, self.boundary, self.boundaries, self.bounds = False, None, None, 0, []
                self.pause_flush = self.in_pause_since = None
                self.last_text = self.s.text()
                self.win += 1
                self.ev("window", start=round(self.start / SR, 2), handover=True, rebase=True)
                return
        self.s.reset()
        self.s.push(self.audio[self.start:end])
        self.s.push(np.zeros(self.chunk + LOOKAHEAD_SAMPLES, np.float32))
        self.chunks += (end - self.start) // self.chunk + 2
        self.commit(self.s.text().split(), "no boundary: dip + overlap", end, time.perf_counter() - t0)
        self.join_next = True
        self.start = max(0, end - int(self.p["overlap_s"] * SR))
        self.restart()

    def commit(self, raw, kind, end, secs):
        words = raw                              # muqatta'at are dropped over the whole transcript in display()
        joined = self.join_next
        self.finished = join_overlap(self.finished, words) if joined else self.finished + words
        self.join_next = False
        w = dict(win=self.win, start=round(self.start / SR, 2), end=round(end / SR, 2), kind=kind, raw=" ".join(raw),
                 words=" ".join(words), boundaries=self.boundaries, ms=int(secs * 1000), joined=joined)
        self.windows.append(w)
        self.ev("cut", **w)

    def display(self):
        open_ = self.pause_flush[1] if self.pause_flush else self.last_text.split()
        allw = self.finished + open_
        if self.p["drop_muqattaat"]:
            allw = drop_muqattaat(allw)
        if self.pause_flush or not open_:
            return allw, [], True
        return allw[:-1], allw[-1:], False


# --- server -------------------------------------------------------------------------------------------------------
class Lab:
    def __init__(self, ggml):
        self.s = CppStreamer(ggml, 300, 8, 8, flash_attn=False)
        self.sh = CppStreamer(ggml, 300, 8, 8, flash_attn=False)    # shadow: second model instance
        self.model = Path(ggml).name
        self.params = dict(DEFAULTS)
        self.q: queue.Queue = queue.Queue()
        self.cond = threading.Condition()
        self.version = 0
        self.events = []
        self.source = "idle"
        self.received = 0               # samples handed to the engine so far (for "behind")
        self.wall0 = None
        self.replay_stop = threading.Event()
        self.new_engine()
        threading.Thread(target=self.worker, daemon=True).start()

    def new_engine(self):
        self.events = []
        self.received = 0
        self.eng = Rolling(self.s, self.sh, self.params, self.events.append)

    def publish(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def state(self):
        e = self.eng
        committed, preview, trailing = e.display()
        decoded = e.start + e.fed
        return dict(model=self.model, source=self.source, params=self.params, heard_s=round(e.n / SR, 2),
                    decoded_s=round(decoded / SR, 2), behind_s=round((e.n - decoded) / SR, 2), ms=round(e.ms),
                    chunks=e.chunks, win=e.win, win_start=round(e.start / SR, 2), win_len=round(e.fed / SR, 2),
                    win_text=e.last_text, boundary=round((e.start + e.boundary[0]) / SR, 2) if e.boundary else None,
                    boundaries=e.boundaries, since_change=round((e.fed - e.changed_at) / SR, 1),
                    in_pause=e.in_pause_since is not None, committed=" ".join(committed), preview=" ".join(preview),
                    trailing=trailing, finished_n=len(e.finished), windows=e.windows[-200:], events=self.events[-300:])

    def worker(self):
        while True:
            item = self.q.get()
            if isinstance(item, tuple):          # control
                if item[0] == "reset":
                    self.new_engine()
                elif item[0] == "save":
                    self.source = f"saved {self.save(item[1])}"
                self.publish()
                continue
            self.eng.add(item)
            changed = False
            try:
                while self.eng.step():
                    changed = True
                    if not self.q.empty():
                        break                    # keep audio ingest flowing (energy) while catching up
            except Exception as e:               # keep the lab alive; show the error on the page
                traceback.print_exc()
                self.events.append(dict(t=round(self.eng.n / SR, 2), type="error", win=self.eng.win, why=repr(e)))
                self.eng.restart()
                changed = True
            if changed or self.eng.n % (SR // 2) < len(item):
                self.publish()

    def save(self, tag):
        if self.eng.n < SR:
            return None
        SESSIONS.mkdir(parents=True, exist_ok=True)
        stem = SESSIONS / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}"
        sf.write(stem.with_suffix(".wav"), self.eng.audio[:self.eng.n], SR)
        stem.with_suffix(".json").write_text(json.dumps(dict(params=self.params, model=self.model, windows=self.eng.windows,
                                                             events=self.events, transcript=" ".join(self.eng.display()[0])),
                                                        ensure_ascii=False, indent=1))
        return stem.with_suffix(".wav").name

    def replay(self, path, speed):
        self.replay_stop.clear()
        x = load_audio(path)
        self.q.put(("reset",))
        self.source = f"replay {Path(path).name} ({'max' if speed == 0 else f'{speed:g}x'})"
        block = SR // 50
        t0 = time.time()
        for i in range(0, len(x), block):
            if self.replay_stop.is_set():
                break
            self.q.put(x[i:i + block])
            if speed:
                time.sleep(max(0.0, t0 + (i + block) / SR / speed - time.time()))
            elif self.q.qsize() > 200:
                while self.q.qsize() > 50:
                    time.sleep(0.01)
        if not self.replay_stop.is_set():
            self.q.put(np.zeros(SR * 2, np.float32))   # trailing silence settles the last words
            self.source = f"done: {Path(path).name}"
        self.publish()

    def sources(self):
        out = []
        if SESSIONS.exists():
            out += [str(p) for p in sorted(SESSIONS.glob("*.wav"), reverse=True)]
        app = Path(tempfile.gettempdir()) / "quran-last-session.wav"
        if app.exists():
            out.append(str(app))
        out += [str(p) for p in sorted((ROOT / "runs-live/voices").glob("taraweeh-*/audio.m4a"))]
        out += [str(p) for p in sorted((ROOT / "data/taraweeh-1446").glob("*.m4a"))][:20]
        return out


def load_audio(path):
    path = str(path)
    if path.endswith(".wav"):
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr == SR:
            return x
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def serve(lab: Lab, port: int):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body: bytes, ctype: str, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj):
            self.send(json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/view":
                self.send(PAGE.with_name("rolling_view.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/font.ttf":
                self.send(FONT.read_bytes(), "font/ttf")
            elif u.path == "/sources":
                self.json(lab.sources())
            elif u.path == "/series":
                e, a = lab.eng, int(qs.get("from", ["0"])[0])
                n = len(e.db) - 2
                self.json(dict(start=a, db=[round(v, 1) for v in e.db[a:n]], loc=[round(v, 1) for v in e.loc[a:n]],
                               quiet=[1 if e.quiet(f) else 0 for f in range(a, n)]))
            elif u.path == "/clip":
                e = lab.eng
                a, b = (int(float(qs[k][0]) * SR) for k in ("start", "end"))
                buf = io.BytesIO()
                sf.write(buf, e.audio[max(0, a):min(b, e.n)], SR, format="WAV")
                self.send(buf.getvalue(), "audio/wav")
            elif u.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with lab.cond:
                            lab.cond.wait_for(lambda: lab.version != seen, timeout=10)
                            seen = lab.version
                        self.wfile.write(f"data: {json.dumps(lab.state(), ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.1)          # at most ~10 updates/s per page
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            u = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if u.path == "/audio":               # browser mic: float32 LE, 16 kHz mono
                lab.q.put(np.frombuffer(body, np.float32).copy())
                self.send(b"", "text/plain", 204)
                return
            msg = json.loads(body or b"{}")
            if u.path == "/params":
                for k, v in msg.items():
                    if k in DEFAULTS:
                        lab.params[k] = type(DEFAULTS[k])(v)
                lab.publish()
                self.json(lab.params)
            elif u.path == "/control":
                a = msg.get("action")
                if a == "mic-start":
                    lab.replay_stop.set()
                    lab.q.put(("reset",))
                    lab.source = "browser mic"
                elif a == "mic-stop":
                    lab.q.put(np.zeros(SR * 2, np.float32))    # trailing silence settles the last words
                    lab.q.put(("save", "mic"))
                elif a == "replay":
                    lab.replay_stop.set()
                    threading.Thread(target=lab.replay, args=(msg["path"], float(msg.get("speed", 1))), daemon=True).start()
                elif a == "stop":
                    lab.replay_stop.set()
                    lab.source = "stopped"
                elif a == "reset":
                    lab.replay_stop.set()
                    lab.q.put(("reset",))
                    lab.source = "idle"
                elif a == "defaults":
                    lab.params.clear()
                    lab.params.update(DEFAULTS)
                lab.publish()
                self.json(dict(ok=True, source=lab.source))
            else:
                self.send_error(404)

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggml", default=str(ROOT / "models/ggml/ggml-quran-stream-ep1-17360-q5_1.bin"),
                    help="default: the model the app bundles")
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    lab = Lab(args.ggml)
    print(f"model {lab.model}\nopen http://localhost:{args.port}", flush=True)
    serve(lab, args.port)


if __name__ == "__main__":
    main()
