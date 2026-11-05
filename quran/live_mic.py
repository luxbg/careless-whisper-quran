"""Live microphone -> streaming Whisper (block-causal encoder + LoRA) -> web page in the Uthmani Hafs font.

    python -m quran.live_mic                                       # whisper.cpp engine, then open http://localhost:8765
    python -m quran.live_mic --engine torch --lora mac_test/final.ckpt
    python -m quran.live_mic --lora mac_test/final.ckpt --wav clip.flac   # replay a file as if it were the mic

Recitation is cut into segments at pauses: each segment streams from a fresh model state, finished segments
become lines on the page. Speech without a pause is cut every --max-seg-s (default 8 s); the next segment starts
with the last --overlap-s (default 3 s) of audio, a rolling buffer, and only the words after the point where its
text lines up with the line so far are added, so no word is lost at the cut and the line keeps growing.
Decoding settings match the evaluation (rollback 8, cap 8 tokens per chunk). On the Mac the decoder re-reads the whole segment text every chunk,
so compute grows within a long segment; the page shows ms per chunk and how far behind the mic it is.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import difflib
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from quran.eval_streaming import LOOKAHEAD_SAMPLES, MAX_SAMPLES, sync
from quran.scoring import skeleton
from quran.streaming_io import fold_lora, load_trained
from whisper_rt.audio import SAMPLE_RATE, SpectrogramStream
from whisper_rt.streaming_decoding import DecodingOptions

FONT = Path.home() / "Library/Fonts/UthmanicHafs_V22.ttf"

PAGE = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Live Quran Stream</title>
<style>
@font-face { font-family: Hafs; src: url(/font.ttf); }
:root { --bg: #faf8f3; --fg: #1d1b16; --muted: #8a8578; --live: #0b6e4f; --bar: #efe9dc; }
@media (prefers-color-scheme: dark) { :root { --bg: #15140f; --fg: #ece6d8; --muted: #8f897b; --live: #5fd3a5; --bar: #24221b; } }
body { margin: 0; background: var(--bg); color: var(--fg); font-family: Hafs, serif; }
#status { position: sticky; top: 0; direction: ltr; font: 13px/1.4 -apple-system, system-ui, sans-serif;
  background: var(--bar); color: var(--muted); padding: 8px 16px; display: flex; gap: 18px; flex-wrap: wrap; }
#status b { color: var(--fg); font-weight: 600; }
#text { padding: 24px 16px 40vh; font-size: clamp(28px, 4.2vw, 46px); line-height: 2.1; max-width: 1100px; margin: 0 auto; }
.line { color: var(--fg); }
#current { color: var(--live); }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--muted); margin-right: 6px; }
.dot.on { background: #d33; }
#reset { margin-left: auto; font: inherit; color: var(--fg); background: none; border: 1px solid var(--muted);
  border-radius: 6px; padding: 1px 10px; cursor: pointer; }
</style></head><body>
<div id="status"><span><span id="dot" class="dot"></span><b id="state">connecting</b></span>
<span>chunk <b id="chunk">-</b> ms</span><span>compute <b id="ms">-</b> ms/chunk</span>
<span>behind mic <b id="behind">-</b> s</span><span>segment <b id="seg">-</b> s</span>
<button id="reset">reset transcript</button></div>
<div id="text"><div id="lines"></div><div id="current"></div></div>
<script>
const $ = id => document.getElementById(id);
let shown = 0;
const es = new EventSource('/events');
es.onmessage = e => {
  const s = JSON.parse(e.data);
  if (s.lines.length < shown) { $('lines').replaceChildren(); shown = 0; }
  while (shown < s.lines.length) { const d = document.createElement('div'); d.className = 'line';
    d.textContent = s.lines[shown++]; $('lines').appendChild(d); }
  $('current').textContent = s.current;
  $('state').textContent = s.state; $('dot').classList.toggle('on', s.state === 'listening');
  $('chunk').textContent = s.chunk_ms; $('ms').textContent = s.ms; $('behind').textContent = s.behind;
  $('seg').textContent = s.seg_s;
  if (s.current) window.scrollTo(0, document.body.scrollHeight);
};
$('reset').onclick = () => fetch('/reset', { method: 'POST' });
es.onerror = () => { $('state').textContent = 'disconnected'; };
</script></body></html>"""


class State:
    def __init__(self, chunk_ms):
        self.cond = threading.Condition()
        self.data = {"lines": [], "current": "", "state": "loading model", "chunk_ms": chunk_ms,
                     "ms": "-", "behind": "-", "seg_s": "-"}
        self.version = 0
        self.reset = threading.Event()  # set by POST /reset, consumed by the decode loop

    def update(self, **kw):
        with self.cond:
            self.data.update(kw)
            self.version += 1
            self.cond.notify_all()


def serve(state: State, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/font.ttf":
                self.send_response(200)
                self.send_header("Content-Type", "font/ttf")
                self.end_headers()
                self.wfile.write(FONT.read_bytes())
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with state.cond:
                            state.cond.wait_for(lambda: state.version != seen, timeout=15)
                            seen, payload = state.version, json.dumps(state.data, ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/reset":
                state.reset.set()
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def audio_source(args, out: queue.Queue):
    """Pushes float32 mono 16 kHz blocks; a --wav file is played at real time speed."""
    block = SAMPLE_RATE // 50  # 20 ms
    if args.wav:
        audio, sr = sf.read(args.wav, dtype="float32")
        assert sr == SAMPLE_RATE, "resample to 16 kHz first"
        audio = audio if audio.ndim == 1 else audio.mean(axis=1)
        audio = np.concatenate([audio, np.zeros(SAMPLE_RATE * 2, dtype=np.float32)])
        t0 = time.time()
        for i in range(0, len(audio), block):
            out.put(audio[i:i + block])
            time.sleep(max(0.0, t0 + (i + block) / SAMPLE_RATE - time.time()))
        out.put(None)
        return
    import sounddevice as sd
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=block,
                            device=args.device, callback=lambda data, *_: out.put(data[:, 0].copy()))
    stream.start()
    threading.Event().wait()


class Segment:
    """One streaming pass from a fresh model state (the logic of eval_streaming.stream_clip, fed live)."""

    def __init__(self, model, args, preroll: np.ndarray):
        model.reset(use_stream=True)
        self.cap = min(MAX_SAMPLES, int(args.max_seg_s * SAMPLE_RATE))
        self.model, self.args = model, args
        self.options = DecodingOptions(
            language="ar", gran=args.chunk_ms // 20, single_frame_mel=True, without_timestamps=True,
            beam_size=1, temperature=0.0, look_ahead_blocks=1, stream_decode=True, use_kv_cache=False,
            use_ca_kv_cache=True, n_tokens_look_back=args.look_back, max_tokens_per_chunk=args.max_tokens)
        self.spec = SpectrogramStream(n_mels=model.dims.n_mels)
        self.chunk = int(args.chunk_ms / 1000 * SAMPLE_RATE)
        self.wav = preroll.copy()
        self.i = 0
        self.text = ""

    def ready(self):
        return len(self.wav) >= (self.i + 1) * self.chunk + LOOKAHEAD_SAMPLES

    def full(self):
        return (self.i + 2) * self.chunk + LOOKAHEAD_SAMPLES > self.cap

    def step(self, device):
        lo = 0 if self.i == 0 else self.i * self.chunk + LOOKAHEAD_SAMPLES
        frame = self.wav[lo:(self.i + 1) * self.chunk + LOOKAHEAD_SAMPLES]
        sync(device)
        t0 = time.perf_counter()
        mel = self.spec.calc_mel_with_new_frame(torch.from_numpy(frame).to(device))
        self.text = self.model.decode(mel.squeeze(0), self.options).text.strip()
        sync(device)
        self.i += 1
        return time.perf_counter() - t0


class CppSegment:
    """Same interface as Segment, backed by whisper.cpp (quran.stream_cpp): decoder ~10x cheaper than PyTorch."""

    def __init__(self, streamer, preroll: np.ndarray, max_seg_s: float):
        streamer.reset()
        self.cap = int(max_seg_s * SAMPLE_RATE)
        streamer.wav = preroll.astype(np.float32).copy()
        self.s = streamer
        self.text = ""

    @property
    def wav(self):
        return self.s.wav

    @wav.setter
    def wav(self, value):
        self.s.wav = value

    @property
    def i(self):
        return self.s.i

    def ready(self):
        return len(self.s.wav) >= (self.s.i + 1) * self.s.chunk + LOOKAHEAD_SAMPLES and not self.full()

    def full(self):
        return self.s.full() or (self.s.i + 2) * self.s.chunk + LOOKAHEAD_SAMPLES > self.cap

    def step(self, device):
        s = self.s
        lo = 0 if s.i == 0 else s.i * s.chunk + LOOKAHEAD_SAMPLES
        dt, self.text = s.step(s.wav[lo:(s.i + 1) * s.chunk + LOOKAHEAD_SAMPLES])
        return dt


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def join_overlap(head: list, new: list, settled: bool, window: int = 6) -> list:
    """head = words already said in this line, new = words of the segment that re-heard head's last --overlap-s.
    Aligns head's last `window` words with new's first `window` (fuzzy on bare letters, monotonic, so a word cut
    at either edge still matches its whole form) and joins at the last pair both agree on, keeping head's form of
    that word unless it is head's last (then the fuller one): head's words after it were cut off, new's words before
    it start mid-speech. The window keeps an earlier copy of a repeated word from matching. Without a match the overlap is probably still being
    decoded: show head only, unless settled (new is well past the overlap), then append (a duplicate, never a loss)."""
    if not head:
        return list(new)
    base = max(0, len(head) - window)
    a_w, b_w = [skeleton(w) for w in head[base:]], [skeleton(w) for w in new[:window]]
    # best[i][j]: (total similarity, last pair) aligning a_w[:i] with b_w[:j]
    best = [[(0.0, None)] * (len(b_w) + 1) for _ in range(len(a_w) + 1)]
    for i in range(1, len(a_w) + 1):
        for j in range(1, len(b_w) + 1):
            cand = max(best[i - 1][j], best[i][j - 1], key=lambda t: t[0])
            sim = _sim(a_w[i - 1], b_w[j - 1])
            if sim >= 0.6 and best[i - 1][j - 1][0] + sim > cand[0]:
                cand = (best[i - 1][j - 1][0] + sim, (i - 1, j - 1))
            best[i][j] = cand
    pair = best[-1][-1][1]
    if pair is None:
        return head + new if settled else list(head)
    i, j = pair
    word = head[base + i]  # head heard it with more context ...
    if base + i == len(head) - 1:  # ... unless it is head's last word, maybe cut off: fuller form wins
        word = max(word, new[j], key=lambda w: (len(skeleton(w)), len(w)))
    return head[:base + i] + [word] + new[j + 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/quran-turbo.pt")
    ap.add_argument("--engine", choices=["cpp", "torch"], default="cpp", help="cpp = whisper.cpp Metal (fast decoder)")
    ap.add_argument("--ggml", default="models/ggml/ggml-quran-stream-24900-f16.bin", help="cpp engine model")
    ap.add_argument("--lora", help="torch engine: LoRA checkpoint")
    ap.add_argument("--chunk-ms", type=int, default=None, help="default 300 (cpp) / 600 (torch)")
    ap.add_argument("--look-back", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--max-seg-s", type=float, default=8.0, help="cut speech without a pause into segments this long")
    ap.add_argument("--overlap-s", type=float, default=3.0, help="audio each cut segment shares with the next")
    ap.add_argument("--pause-ms", type=int, default=900, help="silence that ends a segment")
    ap.add_argument("--speech-db", type=float, default=12.0, help="speech = this many dB above the noise floor")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default=None, help="sounddevice input device (name or index)")
    ap.add_argument("--wav", help="replay this file instead of the microphone")
    ap.add_argument("--torch-device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    args.chunk_ms = args.chunk_ms or (300 if args.engine == "cpp" else 600)

    state = State(args.chunk_ms)
    threading.Thread(target=serve, args=(state, args.port), daemon=True).start()
    print(f"open http://localhost:{args.port}", flush=True)
    dev = args.torch_device
    if args.engine == "cpp":
        from quran.stream_cpp import CppStreamer
        streamer = CppStreamer(args.ggml, args.chunk_ms, args.look_back, args.max_tokens, flash_attn=False)
        new_segment = lambda preroll: CppSegment(streamer, preroll, args.max_seg_s)
    else:
        model = fold_lora(load_trained(args.base, args.lora, dev))  # LoRA folded: ~25% faster per chunk
        new_segment = lambda preroll: Segment(model, args, preroll)
    state.update(state="listening")

    blocks: queue.Queue = queue.Queue()
    threading.Thread(target=audio_source, args=(args, blocks), daemon=True).start()

    pause_blocks = args.pause_ms // 20
    preroll_blocks = 15  # keep 300 ms before speech starts so the first letter isn't clipped
    floor_db = -60.0
    recent: list = []
    overlap = int(args.overlap_s * SAMPLE_RATE)
    seg, quiet, lines = None, 0, []
    window = 6  # join window in words, re-estimated at each cut
    head: list = []  # words of the current line from segments already cut (no pause between them)
    compute_ms = "-"
    while True:
        b = blocks.get()
        if b is None:
            break
        if state.reset.is_set():  # drop finished lines and the segment in progress
            state.reset.clear()
            seg, lines, head = None, [], []
            state.update(lines=lines, current="", seg_s="-")
        db = 20 * np.log10(np.sqrt(np.mean(b ** 2)) + 1e-9)
        floor_db = db if db < floor_db else floor_db + 0.01  # noise floor: drops at once, rises 0.5 dB/s
        speech = db > floor_db + args.speech_db
        recent = (recent + [b])[-preroll_blocks:]
        if seg is None:
            if not speech:
                continue
            seg, quiet = new_segment(np.concatenate(recent[:-1]) if len(recent) > 1 else np.zeros(0, np.float32)), 0
        seg.wav = np.concatenate([seg.wav, b])
        quiet = 0 if speech else quiet + 1
        while seg.ready():
            compute_ms = int(seg.step(dev) * 1000)
        # audio still waiting: queued mic blocks + the part of the segment not decoded yet
        behind = blocks.qsize() * 0.02 + max(0.0, len(seg.wav) / SAMPLE_RATE - seg.i * args.chunk_ms / 1000)
        settled = seg.i * args.chunk_ms / 1000 > args.overlap_s + 1.0
        words = join_overlap(head, seg.text.split(), settled, window)
        if quiet >= pause_blocks:
            words = join_overlap(head, seg.text.split(), True, window)  # final: an unmatched tail is appended, never lost
            if words:
                lines.append(" ".join(words))
            seg, head = None, []
            state.update(lines=lines, current="", ms=compute_ms, behind=f"{blocks.qsize() * 0.02:.1f}", seg_s="-")
            continue
        if seg.full():  # no pause yet: hand off to a segment that re-hears the last overlap_s
            head = words
            rate = len(seg.text.split()) / (len(seg.wav) / SAMPLE_RATE)  # words/s, sizes the join window
            window = int(rate * args.overlap_s) + 3
            seg = new_segment(seg.wav[-overlap:])
        state.update(lines=lines, current=" ".join(words), ms=compute_ms, behind=f"{behind:.1f}",
                     seg_s=f"{len(seg.wav) / SAMPLE_RATE:.0f}")
    if seg is not None:
        head = join_overlap(head, seg.text.split(), True, window)
    if head:
        lines.append(" ".join(head))
    state.update(lines=lines, current="", state="finished (file replay)")
    print("\n".join(lines), flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
