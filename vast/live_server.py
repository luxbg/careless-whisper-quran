"""Mac-side live dashboard server: one persistent SSH stream from the box (vast/status_json.py every
INTERVAL s), Vast billing every 60 s and runs-box/session.log, pushed to browsers over a WebSocket at /ws.
Also serves hf_work/ statically (dashboard at /dashboard/) and keeps the *.json files there current, so the
page can fall back to polling. Replaces `http.server` + vast/dashboard_poll.sh.

Usage: .venv/bin/python vast/live_server.py [--port 8765]     (box from runs-box/BOX)
"""
import argparse
import asyncio
import json
import os
import shutil
import ssl
import urllib.request
from pathlib import Path

from aiohttp import WSMsgType, web

REPO = Path(__file__).resolve().parent.parent
WEB = REPO / "hf_work"
OUT = WEB / "dashboard"
INTERVAL = 2
latest: dict[str, str] = {}  # kind -> last JSON text, sent to every new client
clients: set[web.WebSocketResponse] = set()
# Hosted copy on Vercel (vercel-dash/): the box pushes status itself; billing and session come only from here.
DASH = Path.home() / ".config/quran-dash"
try:
    import certifi  # python.org Python on macOS ships without CA certs
    SSL = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL = None


def push_hosted(kind: str, payload: str):
    try:
        url, tok = (DASH / "url").read_text().strip(), (DASH / "push_token").read_text().strip()
        req = urllib.request.Request(f"{url}/api/push?k={kind}", payload.encode(), {"x-push-token": tok, "Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=15, context=SSL).close()
    except FileNotFoundError:
        pass
    except Exception as e:
        print("hosted push:", kind, e)


async def publish(kind: str, payload: str):
    try:
        json.loads(payload)
    except ValueError:  # a line cut short by an ssh hiccup: skip it, never store it
        print(f"{kind}: dropped malformed payload ({len(payload)} bytes)")
        return
    latest[kind] = payload
    (OUT / f"{kind}.json").write_text(payload)
    if kind != "status":
        asyncio.get_running_loop().run_in_executor(None, push_hosted, kind, payload)
    msg = json.dumps({"kind": kind, "data": json.loads(payload)}, ensure_ascii=False)
    for ws in list(clients):
        try:
            await ws.send_str(msg)
        except ConnectionResetError:
            clients.discard(ws)


async def box_stream():
    """Keep an ssh session open that prints one status JSON line every INTERVAL s; reconnect on any drop."""
    while True:
        _id, port, host = (REPO / "runs-box/BOX").read_text().split()
        cmd = ["ssh", "-p", port, "-i", str(Path.home() / ".ssh/vastai_quran"), "-o", "ConnectTimeout=15",
               "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR", f"root@{host}",
               f"while true; do python3 /workspace/careless-whisper-quran/vast/status_json.py; sleep {INTERVAL}; done"]
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                                                    limit=16 * 2**20)
        async for line in proc.stdout:
            if line.startswith(b"{"):
                await publish("status", line.decode(errors="replace"))
        await proc.wait()
        await asyncio.sleep(5)


async def billing_loop():
    vast = str(REPO / ".venv-tools/bin/vastai")
    while True:
        try:
            box_id = (REPO / "runs-box/BOX").read_text().split()[0]
            async def run(*a):
                p = await asyncio.create_subprocess_exec(vast, *a, "--raw", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
                return json.loads((await p.communicate())[0])
            inst, user = await run("show", "instance", box_id), await run("show", "user")
            await publish("billing", json.dumps({"gpu": inst.get("gpu_name"), "dph": inst.get("dph_total"), "start": inst.get("start_date"),
                                                 "status": inst.get("actual_status"), "credit": user.get("credit")}))
        except Exception as e:  # vastai hiccup: keep the last value
            print("billing:", e)
        await asyncio.sleep(60)


async def session_loop():
    log, seen = REPO / "runs-box/session.log", None
    while True:
        if log.exists() and (m := log.stat().st_mtime) != seen:
            seen = m
            lines = log.read_text(errors="replace").splitlines()[-300:]
            await publish("session", json.dumps({"lines": lines}, ensure_ascii=False))
        await asyncio.sleep(2)


async def ws_handler(request):
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    clients.add(ws)
    for kind, payload in latest.items():
        await ws.send_str(json.dumps({"kind": kind, "data": json.loads(payload)}, ensure_ascii=False))
    async for msg in ws:
        if msg.type == WSMsgType.ERROR:
            break
    clients.discard(ws)
    return ws


async def start_background(app):
    app["tasks"] = [asyncio.create_task(f()) for f in (box_stream, billing_loop, session_loop)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from the LAN (phone on the same Wi-Fi)")
    ap.add_argument("--page", default=os.environ.get("DASH", "dashboard_full.html"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "vast" / args.page, OUT / "index.html")
    app = web.Application()
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/", lambda r: web.HTTPFound("/dashboard/"))
    app.router.add_get("/dashboard/", lambda r: web.FileResponse(OUT / "index.html", headers={"Cache-Control": "no-store"}))
    app.router.add_static("/", WEB, show_index=True)
    app.on_startup.append(start_background)
    web.run_app(app, host=args.host, port=args.port, print=lambda *_: print(f"live dashboard http://{args.host}:{args.port}/dashboard/"))


if __name__ == "__main__":
    main()
