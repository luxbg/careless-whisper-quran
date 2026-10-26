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


def main():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    runs = [run_info(p) for p in sorted(RUNS.glob("*.log"))
            if p.stem.startswith(("offline-", "s24900-"))]
    sync = (RUNS / "hf_sync.log").read_text().strip().splitlines()[-1:] if (RUNS / "hf_sync.log").exists() else []
    print(json.dumps({"time": time.time(), "gpu": gpu, "runs": runs, "hf_sync": sync[0] if sync else None,
                      "markers": [p.name for p in RUNS.glob("*-DONE")]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
