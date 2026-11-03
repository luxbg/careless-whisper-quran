"""Local realtime training dashboard: one ssh stream of vast/box_metrics.py (2 samples/s), pushed to browsers over a
WebSocket. Box from runs-box/BOX (`<id> <ssh port> <host>`). Listens on localhost only.

Usage: .venv/bin/python vast/metrics_server.py [--port 8771]     then open http://127.0.0.1:8771
"""
import argparse
import asyncio
import collections
import json
import time
from pathlib import Path

from aiohttp import WSMsgType, web

HERE = Path(__file__).resolve().parent
EVENTS = HERE.parent / "runs-box/monitor-events.log"
clients: set[asyncio.Queue] = set()
history = collections.deque(maxlen=1200)  # 10 min of samples, so a reloaded page keeps its charts
link = {"up": False}


def event(text):
    with open(EVENTS, "a") as f:
        f.write(f"{time.strftime('%FT%T')} {text}\n")


async def publish(msg):
    for q in clients:  # queued, so one slow or frozen tab can't hold up the stream for the others
        if q.full():
            q.get_nowait()
        q.put_nowait(msg)


async def box_stream():
    """Send the sampler over ssh stdin and forward its lines; reconnect on any drop."""
    while True:
        _id, port, host = (HERE.parent / "runs-box/BOX").read_text().split()
        proc = await asyncio.create_subprocess_exec(
            "ssh", "-p", port, "-i", str(Path.home() / ".ssh/vastai_quran"), "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR", f"root@{host}", "python3 -u -",
            stdin=open(HERE / "box_metrics.py", "rb"), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=2**20)
        last = time.time()
        async for line in proc.stdout:
            if not line.startswith(b"{"):
                continue
            now = time.time()
            if now - last > 3:
                event(f"box stream gap {now - last:.1f}s")
            last = now
            text = line.decode(errors="replace")
            history.append(text)
            if not link["up"]:
                link["up"] = True
                event("box stream up")
                await publish(json.dumps({"link": True}))
            await publish(text)
        code = await proc.wait()
        link["up"] = False
        event(f"box stream ended, ssh exit {code}")
        await publish(json.dumps({"link": False}))
        await asyncio.sleep(3)


async def send_loop(ws, q):
    while True:
        await ws.send_str(await q.get())


async def ws_handler(request):
    ws = web.WebSocketResponse()  # no heartbeat: on localhost a closed tab is seen at once, and it would drop background tabs
    await ws.prepare(request)
    await ws.send_str(json.dumps({"link": link["up"], "history": [json.loads(x) for x in history]}))
    q = asyncio.Queue(maxsize=8)
    clients.add(q)
    sender = asyncio.create_task(send_loop(ws, q))
    event(f"page connected, {len(clients)} open")
    try:
        async for msg in ws:
            if msg.type == WSMsgType.ERROR:
                break
    finally:
        clients.discard(q)
        sender.cancel()
        event(f"page disconnected, code {ws.close_code}, {len(clients)} open")
    return ws


async def page(_request):
    return web.FileResponse(HERE / "metrics.html")


async def start_stream(app):
    app["stream"] = asyncio.create_task(box_stream())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    args = ap.parse_args()
    app = web.Application()
    app.add_routes([web.get("/", page), web.get("/ws", ws_handler)])
    app.on_startup.append(start_stream)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)
