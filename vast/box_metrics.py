"""Sent to the box over ssh stdin by vast/metrics_server.py: prints one JSON line of CPU, GPU and training progress
twice a second. Standard library only, and niced so it can't slow training."""
import collections
import json
import os
import re
import subprocess
import threading
import time

LOG = "/workspace/careless-whisper-quran/runs/train-full.log"
TRAIN_BAR = re.compile(r"Epoch (\d+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[[^\]<]*<[^,\]]*,\s*([\d.]+)(s/it|it/s)(?:.*?train/loss=([\d.]+))?")
VAL_BAR = re.compile(r"Validation DataLoader \d+:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")
STEP_LINE = re.compile(r"\] step (\d+)/(\d+) epoch \d+ loss \S+ kd \S+ lr (\S+)")
VAL_LINE = re.compile(r"VAL step (\d+) val/wer_epoch=([\d.]+) val/cer_epoch=([\d.]+)")
GPU_FIELDS = "utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.gr,name"
VAL_S = 150  # shortcut: assumed length of one validation pass, measure it if the time left needs to be exact


def parse_progress(text, state):
    """Update state from new log text. tqdm redraws with \\r, so each piece is one redraw; the last one sets the phase."""
    for piece in re.split(r"[\r\n]+", text):
        if m := TRAIN_BAR.search(piece):
            state["phase"], state["epoch"], state["batch"], state["batches"] = "training", int(m[1]), int(m[2]), int(m[3])
            state["step"] = int(m[1]) * int(m[3]) + int(m[2])
            state["bar_rate"] = float(m[4]) if m[5] == "it/s" else 1 / max(float(m[4]), 1e-9)
            state["loss"] = float(m[6]) if m[6] else state.get("loss")
        elif m := VAL_BAR.search(piece):
            state["phase"], state["val_batch"], state["val_batches"] = "validating", int(m[1]), int(m[2])
        elif m := STEP_LINE.search(piece):
            state["total"], state["lr"] = int(m[2]), float(m[3])
        elif m := VAL_LINE.search(piece):
            state["vals"] = state.get("vals", [])[-9:] + [dict(step=int(m[1]), wer=float(m[2]), cer=float(m[3]))]
    return state


def time_left(state, rate):
    """Seconds to the last step, including the validation passes still ahead (4 per epoch, the run's last one included)."""
    if not rate or "step" not in state or "total" not in state:
        return None
    left = max(0, state["total"] - state["step"])
    every = state["batches"] // 4
    vals = left // every if every else 0
    return left / rate + vals * VAL_S


def cpu_times():
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if not line.startswith("cpu"):
                break
            name, *v = line.split()
            v = list(map(int, v[:8]))
            out[name] = (sum(v), v[3] + v[4])  # total, idle + iowait
    return out


def cpu_percent(old, new):
    pct = {}
    for k in new:
        total, idle = new[k][0] - old[k][0], new[k][1] - old[k][1]
        pct[k] = round(100 * (total - idle) / total, 1) if total else 0.0
    return pct


def memory():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0])
    return round((m["MemTotal"] - m["MemAvailable"]) / 2**20, 1), round(m["MemTotal"] / 2**20, 1)


def main():
    os.nice(19)
    gpu = {}

    def read_gpu():
        p = subprocess.Popen(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits", "-lms", "500"],
                             stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            f = [x.strip() for x in line.split(",")]
            num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
            gpu.update(util=num(f[0]), mem_util=num(f[1]), mem_used=num(f[2]), mem_total=num(f[3]), power=num(f[4]),
                       power_limit=num(f[5]), temp=num(f[6]), clock=num(f[7]), name=f[8])

    threading.Thread(target=read_gpu, daemon=True).start()
    state = {"phase": "waiting"}
    offset = max(0, os.path.getsize(LOG) - 4_000_000) if os.path.exists(LOG) else 0  # enough for recent VAL lines
    tail = ""
    steps = collections.deque()
    old = cpu_times()
    while True:
        time.sleep(0.5)
        new = cpu_times()
        pct = cpu_percent(old, new)
        old = new
        if os.path.exists(LOG):
            with open(LOG, "rb") as f:
                f.seek(offset)
                data = f.read()
            offset += len(data)
            text = tail + data.decode(errors="replace")
            cut = max(text.rfind("\r"), text.rfind("\n"))
            parse_progress(text[:cut + 1], state)
            tail = text[cut + 1:]
            age = time.time() - os.path.getmtime(LOG)
        else:
            age = None
        now = time.time()
        if state["phase"] == "validating":
            steps.clear()  # a validation pass isn't training speed
        elif "step" in state and (not steps or steps[-1][1] != state["step"]):
            steps.append((now, state["step"]))
        while steps and now - steps[0][0] > 600:
            steps.popleft()
        rate = None
        if len(steps) >= 2 and steps[-1][0] - steps[0][0] >= 30:
            rate = (steps[-1][1] - steps[0][1]) / (steps[-1][0] - steps[0][0])
        rate = rate or state.get("bar_rate")
        ram_used, ram_total = memory()
        cores = [pct[k] for k in sorted((k for k in pct if k != "cpu"), key=lambda k: int(k[3:]))]
        print(json.dumps({"t": now, "cpu": pct["cpu"], "cores": cores, "ram_used": ram_used, "ram_total": ram_total, "gpu": gpu,
                          "train": {**state, "rate": rate, "left_s": time_left(state, rate), "log_age_s": age}}), flush=True)


if __name__ == "__main__":
    main()
