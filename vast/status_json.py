"""On the box: one JSON snapshot of every eval/prep log in runs/ (read by the Mac dashboard poller)."""
import csv
import json
import os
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


TRAIN = re.compile(r"(\d+)/(\d+|\?) \[[^\]]*?(?P<rate>[\d.]+)(?P<unit>s/it|it/s)[^\]]*?train/loss=(?P<loss>[\d.]+)")
STAMP = re.compile(r"^\[\d{4}-\d\d-\d\dT[\d:]+Z\] .+")


def clean_tail(path: Path, n=14):
    """Last n readable lines: progress bars keep only their latest redraw, onnxruntime warnings dropped."""
    text = re.sub(r"(?<!\n)(\[20\d\d-\d\d-\d\dT[\d:]+Z\] )", r"\n\1", path.read_text(errors="replace")[-200_000:])  # StepLog glued to a bar
    lines = [l.rsplit("\r", 1)[-1].rstrip() for l in text.split("\n")]
    lines = [re.sub(r"\x1b\[[\d;]*m", "", l)[:220] for l in lines if l and "onnxruntime" not in l and "Warning" not in l]
    bar = r"(\d+%\||\| *\d+/\? \[)"  # "NN%|" or, after a resume, "|  | 8900/? ["
    lines = [l for l in lines if not (re.search(r"(it/s|s/it)", l) and not re.search(bar, l))]  # torn progress-bar fragments
    key = lambda l: (m := re.match(r"^(.*?):\s+(\d+%)?\|", l)) and m[1]
    lines = [l for i, l in enumerate(lines) if not (key(l) and i + 1 < len(lines) and key(lines[i + 1]) == key(l))]
    return lines[-n:]


FULL = (RUNS / "full-prep.log").exists()  # option A full run (vast/full_optA.sh) instead of the pilot
STAGE_LOGS = ("full-prep.log", "full-train.log") if FULL else ("pilot.log", "autostart.log", "old/autostart.log")


def steplog_avg(full):
    """Mean s/step over StepLog windows (train.py, real wall time per step) since the restart and since the last
    checkpoint eval finished (evals share the GPU and slow training ~2x, so windows during one would skew it)."""
    lines = re.findall(r"\[(\S+)Z\] step \d+/\d+ epoch \d+ loss \S+ kd \S+ lr \S+ (-|[\d.]+(?= s/step))", full)
    # eval end = last write to any eval log (a killed eval never writes "evals done" or DONE)
    cut = max([time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(f.stat().st_mtime)) for f in RUNS.glob("eval-*/*.log")] or [""])
    if subprocess.run(["pgrep", "-f", "[q]uran.eval_streaming"], capture_output=True).returncode == 0:
        cut = "9999"  # an eval is running now: no clean windows yet
    rates = [r for _, r in lines]
    rates = lines[len(rates) - rates[::-1].index("-") - 1:] if "-" in rates else []  # since the restart
    # a window counts only if it started (previous line's time) after the eval finished
    rates = [float(r) for (t0, _), (t, r) in zip(rates, rates[1:]) if t0 > cut]
    return sum(rates) / len(rates) if rates else None


def train_info():
    log = RUNS / ("train-full.log" if FULL else "train.log")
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
    ep = re.findall(r"Epoch (\d+):", text)
    of = int(m[2]) if m[2] != "?" else None
    if of is None and FULL:  # resumed mid-epoch: Lightning counts the global step against an unknown length
        full = log.read_text(errors="replace")
        of = int(re.search(r"Epoch \d+:[^\[\n]*?\d+/(\d+) \[", full)[1])  # epoch length from the first run's training bar (not a val bar)
        since = full[full.rindex("Sanity Checking"):]  # this attempt only
        bars = re.findall(r"\| *(\d+)/\? \[(\d+):(\d+)(?::(\d+))?<", since)
        bars = [x for x in bars if int(x[0])]  # the bar starts at 0, then jumps to the checkpoint step
        g = int(m[1])
        kd_log = re.findall(r"\] step \d+/\d+ epoch \d+ loss \S+ kd ([\d.e-]+)", since)
        if kd_log:
            kd = kd_log
        avg = steplog_avg(full)  # for the ETA: steadier than the live rate
        # live rate: the last single step, from the bar's elapsed clock at the first redraw of each step count
        sec = lambda x, y, z: int(x) * 3600 + int(y) * 60 + int(z) if z else int(x) * 60 + int(y)
        first = {}
        for n, x, y, z in re.findall(r"\| *(\d+)/\? \[(\d+):(\d+)(?::(\d+))?<", text):
            first.setdefault(int(n), sec(x, y, z))
        n1 = max(first) if first else None
        live = first[n1] - first[n1 - 1] if n1 and n1 - 1 in first and first[n1] >= first[n1 - 1] else None
        if avg or live is not None:
            s_per_step = avg or live
        elif len(bars) > 1:  # Lightning's rate counts the skipped steps; use elapsed time over steps actually run
            (s0, *_), (s1, x, y, z) = bars[0], bars[-1]
            s_per_step = sec(x, y, z) / max(int(s1) - int(s0), 1)
        return {"step": g % of, "of": of, "epoch": g // of, "s_per_step": s_per_step, "s_per_step_avg": avg or s_per_step,
                "loss": float(m["loss"]), "kd": float(kd[-1]) if kd else None}
    avg = steplog_avg(log.read_text(errors="replace")) if FULL else None
    return {"step": int(m[1]), "of": of, "epoch": int(ep[-1]) if ep else None, "s_per_step": avg or s_per_step, "s_per_step_avg": avg or s_per_step, "loss": float(m["loss"]), "kd": float(kd[-1]) if kd else None}


def data_sizes():
    """Bytes on disk per data dir + the HF download cache: shows progress while a download prints nothing."""
    root = RUNS.parent
    # du over ~100 GB of small files takes ~10 s: run it in the background at most every 2 min, show the last result
    cache = Path("/tmp/status_du")
    dirs = [d for d in (root / "prepared", root / "prepared-muaalem", root / "prepared-muaalem-full") if d.exists()]
    if dirs and (not cache.exists() or time.time() - cache.stat().st_mtime > 120):
        cache.touch()
        subprocess.Popen(f"du -sh {' '.join(map(str, dirs))} > /tmp/status_du.new && mv /tmp/status_du.new {cache}",
                         shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    out = cache.read_text().split("\n") if cache.exists() else []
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


def cpu_percent():
    """Busy share of all cores since the previous snapshot (from /proc/stat)."""
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
    idle, total = f[3] + f[4], sum(f)
    prev = Path("/tmp/status_cpu")
    pct = None
    if prev.exists():
        i0, t0 = map(int, prev.read_text().split())
        pct = 100 * (1 - (idle - i0) / max(total - t0, 1))
    prev.write_text(f"{idle} {total}")
    return pct


def system():
    mem = dict((l.split(":")[0], int(l.split()[1]) * 1024) for l in Path("/proc/meminfo").read_text().splitlines())
    ram_used, ram_total = mem["MemTotal"] - mem["MemAvailable"], mem["MemTotal"]
    cg = Path("/sys/fs/cgroup/memory.current")  # the container's own limit, when there is one
    if cg.exists():
        lim = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if lim != "max":
            ram_used, ram_total = int(cg.read_text()), int(lim)
    st = os.statvfs("/workspace")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    procs = subprocess.run(["ps", "-eo", "pcpu,rss,etimes,args", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[1:9]
    return {"cpu_pct": cpu_percent(), "cores": os.cpu_count(), "load": os.getloadavg(),
            "ram_used": ram_used, "ram_total": ram_total,
            "disk_used": (st.f_blocks - st.f_bfree) * st.f_frsize, "disk_total": st.f_blocks * st.f_frsize,
            "gpu": gpu, "procs": [p.strip()[:200] for p in procs]}


def ckpt_evals():
    """vast/eval_ckpt.sh results: one row per runs/eval-<name>/<mode>-<set>.json (WER with reciter restarts forgiven)."""
    rows = []
    for f in sorted(RUNS.glob("eval-*/*.json")):
        try:
            d = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        if "results" not in d:  # eval_detail dumps (Taraweeh) have their own section
            continue
        mode, _, dset = f.stem.partition("-")
        r = next(iter(d.get("results", {}).values()), {})
        sc = r.get("scoring", {})
        rc, raw = sc.get("restart_confirmed") or sc.get("raw") or {}, sc.get("raw", {})
        rows.append({"eval": f.parent.name[5:], "mode": mode, "set": dset, "clips": d.get("clips"),
                     "wer": rc.get("wer"), "cer": rc.get("cer"), "wer_raw": raw.get("wer"),
                     "errors": sc.get("word_errors"), "lag": (r.get("stable_lag_s") or {}).get("mean")})
    return rows


def taraweeh_info():
    """vast/taraweeh_all.sh: align 114 surahs into ayah clips, then the sharded 300 ms streaming eval."""
    o = RUNS / "taraweeh"
    if not (o / "run.log").exists():
        return None
    log = (o / "run.log").read_text(errors="replace")
    aligned = len(list((RUNS.parent / "data/taraweeh-ayahs").glob("*/manifest.tsv")))
    failed = len(re.findall(r"ALIGN FAILED", log))
    stamp = lambda key: next((time.mktime(time.strptime(m, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
                              for m in re.findall(r"\[(\S+)\] " + key, log)), None)
    done = total = 0
    for f in o.glob("eval-*.log"):
        m = re.findall(r"^(\d+)/(\d+) ", f.read_text(errors="replace"), re.M)
        if m:
            done += int(m[-1][0])
            total += int(m[-1][1])
    clips = sum(1 for _ in open(o / "manifest.tsv")) - 1 if (o / "manifest.tsv").exists() else None
    t0 = stamp("eval start")
    # ETA by audio, not clips: each shard runs its clips longest first (eval_detail), so clip counts mislead.
    # The first ~6 min after "eval start" are the 6 model loads (CPU), not decoding.
    eta = None
    if t0 and done and (o / "manifest.tsv").exists():
        dur = sorted((float(l.split("\t")[4]) for l in list(open(o / "manifest.tsv"))[1:]), reverse=True)
        dur = [d for d in dur if d <= 29.9]
        k = len(list(o.glob("eval-*.log"))) or 1
        per = [dur[i::k] for i in range(k)]
        ndone = {}
        for f in o.glob("eval-*.log"):
            m = re.findall(r"^(\d+)/", f.read_text(errors="replace"), re.M)
            ndone[int(f.stem[5:])] = int(m[-1]) if m else 0
        a_done = sum(sum(per[i][:n]) for i, n in ndone.items() if i < k)
        a_all = sum(dur)
        el = time.time() - t0 - 360
        if el > 60 and a_done:
            eta = el / a_done * (a_all - a_done)
    # live detail: each surah being aligned (phase from its log) and each eval stream
    live = []
    for lf in sorted((RUNS.parent / "data/taraweeh-ayahs").glob("*.log")):
        d = lf.with_suffix("")
        if (d / "manifest.tsv").exists():
            continue
        txt = lf.read_text(errors="replace")
        m = re.findall(r"listening (\d+)/(\d+)", txt)
        a = re.search(r"(\d+) s audio, \d+ frames, (\d+) ayahs", txt)
        g = re.findall(r"aligning (\d+)%", txt)
        wavs = len(list(d.glob("*.wav"))) if d.exists() else 0
        if "Traceback" in txt:
            phase, prog = "failed", None
        elif wavs:
            phase, prog = f"writing clips {wavs}", None
        elif "path score" in txt:
            phase, prog = "cutting", None
        elif a:
            phase, prog = f"aligning {g[-1] if g else 0}%", (int(g[-1]) / 100 if g else 0.0)
        elif m:
            phase, prog = f"listening {m[-1][0]}/{m[-1][1]}", int(m[-1][0]) / int(m[-1][1])
        else:
            phase, prog = "listening", None
        live.append({"surah": int(lf.stem), "phase": phase, "progress": prog,
                     "audio_min": round(int(a.group(1)) / 60) if a else None,
                     "age_s": round(time.time() - lf.stat().st_mtime)})
    streams = []
    for f in sorted(o.glob("eval-*.log")):
        m = re.findall(r"^(\d+)/(\d+) (\S+)", f.read_text(errors="replace"), re.M)
        if m:
            streams.append({"k": f.stem[5:], "n": int(m[-1][0]), "of": int(m[-1][1]), "file": m[-1][2],
                            "age_s": round(time.time() - f.stat().st_mtime)})
    return {"live": live, "streams": streams, "aligned": aligned, "surahs": 114, "align_failed": failed, "align_start": stamp("align start"),
            "align_done": stamp("align done"), "clips": clips, "eval_done": done, "eval_start": t0, "eta_s": eta,
            "shards": len(list(o.glob("eval-*.log"))), "done": (o / "DONE").exists(),
            "report": (o / "REPORT-DONE").exists()}


def all_logs(n=80):
    noise = {"gpu.log", "hf_sync.log", "hf_sync_full.log"}  # raw feeds: the System tab shows them better
    files = [*RUNS.glob("*.log"), *RUNS.glob("eval-*/*.log"), *RUNS.glob("taraweeh/*.log")]  # eval_ckpt.sh: runs/eval-<name>/, taraweeh_all.sh: runs/taraweeh/
    if FULL:  # hide the pilot's and older runs' logs (e.g. train.log) once they have been quiet for 12 h
        files = [p for p in files if time.time() - p.stat().st_mtime < 12 * 3600]
    return {str(p.relative_to(RUNS)): clean_tail(p, n) for p in sorted(files, key=lambda p: -p.stat().st_mtime) if p.name not in noise}


def prep_info(stages):
    """Where the pilot is: one entry per phase with done / running / pending and a 0-1 progress where known."""
    root = RUNS.parent
    joined = "\n".join(stages)
    if FULL:
        return full_prep_info(joined)
    order = [("setup", "Box setup", None), ("ea", "EveryAyah data", "prep: EveryAyah"),
             ("unseen", "Muaalem · unseen reciters", "prep: Muaalem unseen"),
             ("seen", "Muaalem · training sample", "prep: Muaalem seen"),
             ("train", "Training", "train:"), ("eval", "Evaluation", "eval:"), ("done", "Done", "pilot done")]
    started = [k for k, _, mark in order if mark is None or mark in joined]
    current = started[-1] if stages else "setup"
    out = []
    for idx, (key, label, _) in enumerate(order):
        state = "done" if order.index(next(o for o in order if o[0] == current)) > idx or current == "done" else \
                "running" if key == current else "pending"
        item = {"key": key, "label": label, "state": state, "progress": 1.0 if state == "done" else None, "detail": ""}
        if key == "setup" and (RUNS / "setup.log").exists():
            tail = (RUNS / "setup.log").read_text(errors="replace").strip().splitlines()[-1:]
            item["detail"] = tail[0][:100] if tail else ""
        if key == "ea" and state == "running":
            item["detail"] = "downloading"
        if key in ("unseen", "seen") and (RUNS / f"prep-{key}.log").exists():
            m = re.findall(r"\[(\d+)/(\d+)\]", (RUNS / f"prep-{key}.log").read_text(errors="replace")[-20_000:])
            if m:
                i, n = map(int, m[-1])
                item.update(detail=f"{i} / {n} files", progress=1.0 if state == "done" else i / n)
            elif key == "seen" and state == "running":  # started before the [i/n] counter existed
                mf = root / "prepared-muaalem" / "manifests"
                k = sum(1 for f in mf.glob("*.done") if not f.name.startswith(("moshaf_5.0", "moshaf_13.0"))) if mf.exists() else 0
                item["detail"] = f"{k} files done"
        if key == "train" and state == "running":
            t = train_info() or {}
            ms = next((int(x) for x in re.findall(r"(\d+) steps", joined)), 1500)
            if t.get("step"):
                item.update(progress=t["step"] / ms, detail=f"step {t['step']} / {ms}")
        out.append(item)
    return out


def full_val():
    """Validation points of the full run from Lightning's metrics.csv (one row per val check)."""
    out = []
    for f in sorted((RUNS.parent / "runs-full").rglob("metrics.csv")):
        for r in csv.DictReader(f.open()):
            if r.get("val/wer_epoch"):
                out.append({"step": int(r["step"]), "epoch": int(r["epoch"]), "wer": float(r["val/wer_epoch"]),
                            "cer": float(r.get("val/cer_epoch") or "nan"), "loss": float(r.get("val/loss_epoch") or "nan")})
    return out


def full_prep_info(joined):
    """Phases of the full run: data prep (EveryAyah, Muaalem) then up to 3 epochs."""
    order = [("ea", "EveryAyah · all reciters", "full prep: EveryAyah"), ("mua", "Muaalem · all mushafs", "full prep: Muaalem"),
             ("train", "Full training (3 epochs max)", "full train:"), ("done", "Done", "full train finished")]
    started = [i for i, (_, _, mark) in enumerate(order) if mark in joined]
    cur = started[-1] if started else 0
    out = []
    for i, (key, label, _) in enumerate(order):
        state = "done" if i < cur or key == "done" and cur == i else "running" if i == cur else "pending"
        item = {"key": key, "label": label, "state": state, "progress": 1.0 if state == "done" else None, "detail": ""}
        if key == "mua" and (RUNS / "full-prep.log").exists():
            m = re.findall(r"\[(\d+)/(\d+)\]", (RUNS / "full-prep.log").read_text(errors="replace")[-20_000:])
            if m:
                a, n = map(int, m[-1])
                item.update(detail=f"{a} / {n} files", progress=1.0 if state == "done" else a / n)
        if key == "train" and state == "running":
            t = train_info() or {}
            if t.get("step"):
                ep = t.get("epoch") or 0
                item.update(progress=(ep + t["step"] / t["of"]) / 3, detail=f"epoch {ep + 1} / 3 · step {t['step']} / {t['of']}")
        out.append(item)
    return out


def main():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    runs = [run_info(p) for p in sorted(RUNS.glob("*.log"))
            if p.stem.startswith(("offline-", "s24900-", "optA-"))]
    stages = [l for f in STAGE_LOGS if (RUNS / f).exists()
              for l in (RUNS / f).read_text(errors="replace").splitlines() if STAMP.match(l)]
    if FULL:  # only the latest full-prep attempt onwards
        starts = [i for i, l in enumerate(stages) if "full prep: EveryAyah" in l]
        stages = stages[starts[-1]:] if starts else stages
    max_steps = next((int(x) for x in re.findall(r"(\d+) steps", " ".join(stages))), None)
    logs = sorted((p for p in RUNS.glob("*.log") if p.stem not in ("hf_sync", "hf_sync_full", "pilot_upload", "pilot", "setup", "gpu", "autostart")), key=lambda p: p.stat().st_mtime)
    newest = logs[-1] if logs else None
    sync = (RUNS / "hf_sync.log").read_text().strip().splitlines()[-1:] if (RUNS / "hf_sync.log").exists() else []
    print(json.dumps({"time": time.time(), "gpu": gpu, "runs": runs, "hf_sync": sync[0] if sync else None,
                      "markers": [p.name for p in RUNS.glob("*-DONE")],
                      "stages": stages[-8:], "max_steps": max_steps, "train": train_info(),
                      "sys": system(), "logs": all_logs(), "prep": prep_info(stages), "full": {"val": full_val()} if FULL else None, "evals": ckpt_evals(), "taraweeh": taraweeh_info(),
                      "log_name": newest.name if newest else None, "log": (clean_tail(newest) if newest else []) + data_sizes()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
