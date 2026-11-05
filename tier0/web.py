"""Live transcription page for the Tier 0 stream: PC microphone -> Stream -> browser, Uthmani font.

    .venv/bin/python tier0/web.py            # then open http://localhost:8780
"""
import argparse
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream as S  # noqa: E402

FONT = Path.home() / "Library/Fonts/UthmanicHafs_V22.ttf"

PAGE = """<!doctype html><meta charset=utf-8><title>Live Quran transcript</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
@font-face{font-family:Uthmani;src:url(/font.ttf)}
:root{--bg:#faf8f3;--fg:#1b1b1b;--dim:#9a9a9a;--bar:#6b6b6b}
@media(prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#ececec;--dim:#6f7680;--bar:#8a8f98}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
#bar{position:sticky;top:0;display:flex;gap:16px;align-items:center;padding:10px 24px;background:var(--bg);
  border-bottom:1px solid #8883;color:var(--bar);font-size:14px}
#bar button{font:inherit;padding:4px 12px;cursor:pointer}
#bar span.s{margin-left:auto}
#t{direction:rtl;text-align:right;font-family:Uthmani,serif;font-size:44px;line-height:2.1;max-width:1000px;
  margin:24px auto 120px;padding:0 24px}
#t .tent{color:var(--dim)}
</style>
<div id=bar><b>Live transcript</b><button onclick="fetch('/reset',{method:'POST'})">Reset</button>
<span id=info></span><span class=s id=stat></span></div>
<div id=t></div>
<script>
const t=document.getElementById('t'),info=document.getElementById('info'),stat=document.getElementById('stat');
let last='';
async function tick(){
  try{
    const s=await (await fetch('/state')).json();
    const key=s.final+'|'+s.tent;
    if(key!==last){
      last=key;
      t.innerHTML='';
      t.append(s.final+' ');
      const sp=document.createElement('span');sp.className='tent';sp.textContent=s.tent;t.append(sp);
      window.scrollTo(0,document.body.scrollHeight);
    }
    info.textContent=`${s.seconds.toFixed(0)} s · window ${s.window_s.toFixed(1)} s · ${s.handovers} handovers`;
    stat.textContent=`${s.ms.toFixed(0)} ms / 300 ms chunk`+(s.lag>1?` · behind ${s.lag.toFixed(1)} s`:'');
  }catch(e){stat.textContent='server offline'}
  setTimeout(tick,150);
}
tick();
</script>"""


class Live:
    def __init__(self, args):
        self.args = args
        self.net = S.load_net(args)
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.reset_flag = False
        self.new_stream()

    def new_stream(self):
        a = self.args
        if getattr(self, 'stream', None):
            self.stream.close()
        self.stream = S.Stream(self.net, a.shadow_start, a.keep_lo, a.keep_hi, a.hard, pad_s=a.pad,
                               log=lambda m: print(m, flush=True))
        self.lag = 0.0

    def worker(self):
        def cb(indata, frames, t, status):
            self.q.put(indata[:, 0].copy())
        with sd.InputStream(samplerate=S.SR, channels=1, dtype="float32", blocksize=1600, callback=cb,
                            device=self.args.mic_device):
            print("listening", flush=True)
            while True:
                x = self.q.get()
                while not self.q.empty():
                    x = np.concatenate([x, self.q.get_nowait()])
                with self.lock:
                    if self.reset_flag:
                        self.reset_flag = False
                        self.new_stream()
                    self.lag = self.q.qsize() * 0.1
                    try:
                        self.stream.push(x)
                    except Exception:
                        import traceback
                        traceback.print_exc()
                        self.stream.close()
                        self.new_stream()

    def state(self):
        with self.lock:
            s = self.stream
            fin, tent = s.transcript()
            ms = float(np.mean(s.step_ms[-20:])) if s.step_ms else 0.0
            return dict(final=fin, tent=tent, handovers=len(s.handovers), seconds=s.end / S.SR,
                        window_s=s.age_s(), ms=ms, lag=self.lag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--base", default=str(S.ROOT / "models/quran-turbo.pt"))
    ap.add_argument("--ckpt", default=str(S.ROOT / "ckpt_ep2/optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt"))
    ap.add_argument("--backend", default="cpp", choices=["cpp", "torch"])
    ap.add_argument("--ggml", default=str(S.ROOT / "models/ggml/ggml-quran-ep2-q5_1.bin"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--mic-device", default=None)
    ap.add_argument("--shadow-start", type=float, default=15.0)
    ap.add_argument("--keep-lo", type=float, default=6.0)
    ap.add_argument("--keep-hi", type=float, default=11.0)
    ap.add_argument("--hard", type=float, default=26.0)
    ap.add_argument("--pad", type=float, default=0.4)
    args = ap.parse_args()
    live = Live(args)
    threading.Thread(target=live.worker, daemon=True).start()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/state":
                self.send(json.dumps(live.state()).encode(), "application/json")
            elif self.path == "/font.ttf" and FONT.exists():
                self.send(FONT.read_bytes(), "font/ttf")
            else:
                self.send(PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            if self.path == "/reset":
                live.reset_flag = True
            self.send(b"ok", "text/plain")

    print(f"open http://localhost:{args.port}" + ("" if FONT.exists() else f"   (font missing: {FONT})"), flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
