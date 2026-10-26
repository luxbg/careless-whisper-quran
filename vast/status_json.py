"""On the box: one JSON snapshot of every eval/prep log in runs/ (read by the Mac dashboard poller)."""
import json
import re
import subprocess
import time
from pathlib import Path

RUNS = Path("/workspace/careless-whisper-quran/runs")
PROGRESS = re.compile(r"\[(?P<mode>[^\]]+)\] (?P<n>\d+)/(?P<total>\d+) clips\s+(?P<min>[\d.]+) min(?:\s+eta (?P<eta>[\d.]+) min)?\s+cer (?P<cer>[\d.]+)(?:\s+stable lag mean (?P<lag>[\d.]+) s)?")


def run_info(path: Path):
    text = path.read_text(errors="replace")
    name = path.stem
    info = {"name": name, "state": "running", "n": 0, "total": None}
    m = None
    for m in PROGRESS.finditer(text):
        pass
    if m:
        info.update(n=int(m["n"]), total=int(m["total"]), minutes=float(m["min"]),
                    eta=float(m["eta"]) if m["eta"] else None, cer=float(m["cer"]),
                    lag=float(m["lag"]) if m["lag"] else None)
    js = path.with_suffix(".json")
    if js.exists():
        try:
            res = next(iter(json.loads(js.read_text())["results"].values()))
            s = res["scoring"]
            rc = s.get("restart_confirmed") or s["raw"]
            info.update(state="done", n=s["clips"], total=s["clips"], wer=rc["wer"], cer=rc["cer"],
                        raw_wer=s["raw"]["wer"], words=s["ref_words"], errors=s["word_errors"],
                        confusions=s["letter_confusions"][:8],
                        lag=(res.get("stable_lag_s") or {}).get("median"),
                        reciters={k: v["raw"] for k, v in res.get("groups", {}).get("reciter", {}).items()})
        except Exception as e:  # half-written file
            info["note"] = str(e)[:80]
    elif "Error" in text[-3000:]:
        info.update(state="error", note=[l for l in text.splitlines() if "Error" in l][-1][:120])
    return info


TRAIN = re.compile(r"(\d+)/(\d+) \[[^\]]*?(?P<rate>[\d.]+)(?P<unit>s/it|it/s)[^\]]*?train/loss=(?P<loss>[\d.]+)")
STAMP = re.compile(r"^\[\d{4}-\d\d-\d\dT[\d:]+Z\] .+")


def clean_tail(path: Path, n=14):
    """Last n readable lines: progress bars keep only their latest redraw, onnxruntime warnings dropped."""
    lines = [l.rsplit("\r", 1)[-1].strip() for l in path.read_text(errors="replace")[-200_000:].split("\n")]
    return [re.sub(r"\x1b\[[\d;]*m", "", l)[:220] for l in lines if l and "onnxruntime" not in l and "Warning" not in l][-n:]


def train_info():
    log = RUNS / "train.log"
    if not log.exists():
        return None
    text = log.read_text(errors="replace")[-50_000:]
    m = None
    for m in TRAIN.finditer(text):
        pass
    if not m:
        return {"step": 0}
    rate = float(m["rate"])
    s_per_step = rate if m["unit"] == "s/it" else 1 / rate
    kd = re.findall(r"train/kd=([\d.]+)", text)
    return {"step": int(m[1]), "s_per_step": s_per_step, "loss": float(m["loss"]), "kd": float(kd[-1]) if kd else None}


def data_sizes():
    """Bytes on disk per data dir + the HF download cache: shows progress while a download prints nothing."""
    root = RUNS.parent
    dirs = [d for d in (root / "prepared", root / "prepared-muaalem", root / "prepared" / ".cache") if d.exists()]
    out = subprocess.run(["du", "-sh", *map(str, dirs)], capture_output=True, text=True).stdout.split("\n")
    lines = [f"[disk] {l.split()[0]}  {Path(l.split()[1]).relative_to(root)}" for l in out if l.strip()]
    # network receive since boot + rate since the previous snapshot (downloads are billed per GB)
    rx = sum(int(l.split()[1]) for l in Path("/proc/net/dev").read_text().splitlines()[2:] if not l.strip().startswith("lo:"))
    prev, now = Path("/tmp/status_rx"), time.time()
    rate = ""
    if prev.exists():
        t0, rx0 = map(float, prev.read_text().split())
        rate = f" · {(rx - rx0) / max(now - t0, 1) / 1e6:.1f} MB/s"
    prev.write_text(f"{now} {rx}")
    return lines + [f"[net] received {rx / 1e9:.1f} GB since boot{rate}"]


def main():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    runs = [run_info(p) for p in sorted(RUNS.glob("*.log"))
            if p.stem.startswith(("offline-", "s24900-", "optA-"))]
    pilot = RUNS / "pilot.log"
    stages = [l for l in pilot.read_text(errors="replace").splitlines() if STAMP.match(l)] if pilot.exists() else []
    max_steps = next((int(x) for x in re.findall(r"(\d+) steps", " ".join(stages))), None)
    logs = sorted((p for p in RUNS.glob("*.log") if p.stem not in ("hf_sync", "pilot", "setup", "gpu")), key=lambda p: p.stat().st_mtime)
    newest = logs[-1] if logs else None
    sync = (RUNS / "hf_sync.log").read_text().strip().splitlines()[-1:] if (RUNS / "hf_sync.log").exists() else []
    print(json.dumps({"time": time.time(), "gpu": gpu, "runs": runs, "hf_sync": sync[0] if sync else None,
                      "markers": [p.name for p in RUNS.glob("*-DONE")],
                      "stages": stages[-8:], "max_steps": max_steps, "train": train_info(),
                      "log_name": newest.name if newest else None, "log": (clean_tail(newest) if newest else []) + data_sizes()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
