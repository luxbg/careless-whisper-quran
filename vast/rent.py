"""Rent a Vast instance and keep it only if SSH actually works within a deadline;
otherwise destroy it and try the next offer. Prints `READY <id> <ssh-port> <ssh-host>`.

Usage: python vast/rent.py --first 29761288 --max-dph 0.70 [--tries 4]
Needs the vastai CLI with an API key already set (`vastai set api-key`, done by you).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

VAST = str(Path(__file__).resolve().parent.parent / ".venv-tools/bin/vastai")
IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"
KEY = str(Path.home() / ".ssh/vastai_quran")
DISK = "200"
QUERY = ('num_gpus=1 verified=true gpu_ram>=23 compute_cap>=800 reliability>0.99 disk_space>=200 '
         'cpu_cores_effective>=12 inet_down>=500 direct_port_count>0 rentable=true '
         'gpu_name in ["RTX 4090","RTX 5090","A100 SXM4","A100 PCIE"]')


def vast(*args):
    out = subprocess.run([VAST, *args, "--raw"], capture_output=True, text=True)
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        return {"error": (out.stdout + out.stderr).strip()}


def offers(max_dph, skip_machines):
    rows = vast("search", "offers", QUERY, "--type", "on-demand", "--storage", "200", "-o", "dph_total")
    return [o for o in rows if isinstance(o, dict) and o["dph_total"] <= max_dph and o["machine_id"] not in skip_machines]


def ssh_ok(port, host):
    r = subprocess.run(["ssh", "-p", str(port), "-i", KEY, "-o", "StrictHostKeyChecking=accept-new",
                        "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", f"root@{host}",
                        "nvidia-smi --query-gpu=name --format=csv,noheader"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip()


def try_offer(offer_id, deadline_s):
    created = vast("create", "instance", str(offer_id), "--image", IMAGE, "--disk", DISK, "--ssh", "--direct",
                   "--label", "quran-stream-bench")
    iid = created.get("new_contract") if isinstance(created, dict) else None
    if not iid:
        print(f"offer {offer_id}: create failed: {created}", flush=True)
        return None
    print(f"offer {offer_id}: instance {iid} created", flush=True)
    time.sleep(10)
    vast("start", "instance", str(iid))  # new instances here come up 'stopped' until started
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        info = vast("show", "instance", str(iid))
        msg = (info.get("status_msg") or "")[:120]
        if "Error" in msg or "error" in msg:
            print(f"  instance {iid}: host error: {msg}", flush=True)
            break
        ports = (info.get("ports") or {}).get("22/tcp")
        if info.get("actual_status") == "running":
            candidates = []
            if ports:
                candidates.append((ports[0]["HostPort"], info.get("public_ipaddr")))
            candidates.append((info.get("ssh_port"), info.get("ssh_host")))
            for port, host in candidates:
                gpu = ssh_ok(port, host)
                if gpu:
                    print(f"READY {iid} {port} {host} {gpu} ${info.get('dph_total', 0):.3f}/h", flush=True)
                    return iid
        time.sleep(15)
    else:
        print(f"  instance {iid}: no SSH within {deadline_s}s", flush=True)
    subprocess.run([VAST, "destroy", "instance", str(iid), "-y"], capture_output=True)
    print(f"  instance {iid}: destroyed", flush=True)
    return None


def main():
    global IMAGE, DISK
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, help="offer id to try first")
    ap.add_argument("--max-dph", type=float, default=0.70)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--deadline", type=int, default=300)
    ap.add_argument("--image", default=IMAGE, help="older driver (offer cuda_max_good < 12.8): pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime")
    ap.add_argument("--disk", default=DISK, help="GB")
    args = ap.parse_args()
    IMAGE, DISK = args.image, args.disk

    tried_machines = set()
    queue = [args.first] if args.first else []
    for _ in range(args.tries):
        if not queue:
            nxt = offers(args.max_dph, tried_machines)
            if not nxt:
                print("no more offers under the price cap", flush=True)
                return
            o = nxt[0]
            print(f"next: offer {o['id']} {o['gpu_name']} machine {o['machine_id']} ${o['dph_total']:.3f}/h "
                  f"rel {o.get('reliability2', 0):.3f} {o.get('geolocation')}", flush=True)
            queue = [o["id"]]
        offer_id = queue.pop(0)
        info = vast("search", "offers", f"id={offer_id}", "-n")
        if isinstance(info, list) and info:
            tried_machines.add(info[0]["machine_id"])
        if try_offer(offer_id, args.deadline):
            return
    print("gave up", flush=True)


if __name__ == "__main__":
    main()
