"""Figures for the model card, from the files in hf_work/remote (as pulled from the HF repo)."""
import csv
import glob
import json
from pathlib import Path

import jiwer
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).parent.parent / "hf_work/remote"  # files pulled from the HF repo
OUT = Path(__file__).parent / "model-card/reports/figures"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def read_metrics(run):
    path = glob.glob(str(R / f"logs/*_{run}_*/*/version_0/metrics.csv"))[0]
    rows = list(csv.DictReader(open(path)))
    train = [(int(r["step"]), float(r["train/loss"])) for r in rows if r.get("train/loss")]
    val = [(int(r["step"]), float(r["val/loss_epoch"])) for r in rows if r.get("val/loss_epoch")]
    return np.array(train), np.array(val)


# 1. training loss (full run): smoothed train loss + in-training validation loss, log scale
train, val = read_metrics("full")
w = 50  # 50 logged points = 500 steps
smooth = np.convolve(train[:, 1], np.ones(w) / w, mode="valid")
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(train[w - 1:, 0], smooth, color=S1, lw=2, label="training loss (500-step mean)")
ax.plot(val[:, 0], val[:, 1], color=S2, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label="validation loss")
ax.axvline(13006, color=INK2, lw=1, ls=(0, (3, 3)))
ax.set_yscale("log")
ax.text(13006, 0.15, "  epoch 2 →", color=INK2, va="center", fontsize=10)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks([0.02, 0.03, 0.05, 0.1, 0.2])
ax.set_xlabel("optimizer step (batch 12)")
ax.set_ylabel("cross-entropy (log scale)")
ax.set_title("Full run: 2 epochs on 156,075 clips", loc="left", fontsize=13, color=INK)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "training_loss.png", dpi=160)
plt.close(fig)

# 2. standalone validation (identical clips/batching for every checkpoint), positionwise CER
ckpts = [("epoch0", 13006, "epoch 1"), ("snap", 17400, "17.4k"), ("snap2", 21300, "21.3k"),
         ("snap3", 22800, "22.8k"), ("snap4", 24900, "24.9k"), ("final", 26012, "final")]
pts = []
for name, step, label in ckpts:
    rows = [json.loads(l) for l in open(R / f"epoch_eval/dumppw_{name}.jsonl")]
    rows = [r for r in rows if r["ref"]]
    refs = [r["ref"] for r in rows]
    pts.append((step, 100 * jiwer.cer(refs, [r["pred_pw"] for r in rows]), 100 * jiwer.wer(refs, [r["pred_pw"] for r in rows]), label))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, k, title in ((axes[0], 1, "Validation CER"), (axes[1], 2, "Validation WER")):
    xs, ys = list(range(len(pts))), [p[k] for p in pts]
    ax.plot(xs, ys, color=S1, lw=2, marker="o", ms=8, mec=SURFACE, mew=2)
    best = int(np.argmin(ys))
    for i, (x, y) in enumerate(zip(xs, ys)):
        if i in (0, best, len(xs) - 1):
            ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10,
                        color=INK if i == best else INK2, fontweight="bold" if i == best else "normal")
    ax.set_xticks(xs, [p[3] for p in pts], fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.margins(y=0.25)
axes[0].set_ylabel("percent, 1,800 validation clips")
fig.tight_layout()
fig.savefig(OUT / "validation_trend.png", dpi=160)
plt.close(fig)

# 3. Mac runtime per 300 ms chunk (20 test clips, M3 Pro); one series, real-time budget marked
bars = [("PyTorch, Metal (reference loop)", 237, 204), ("whisper.cpp, re-encode segment", 250, 196),
        ("whisper.cpp + encoder/cross cache, f16", 50, 45), ("… q8_0", 43, 38), ("… q5_1", 41, 38)]
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(bars))[::-1]
ax.barh(y, [b[1] for b in bars], height=0.55, color=S1)
for yi, b in zip(y, bars):
    inside = b[1] > 150
    ax.text(b[1] - 8 if inside else b[1] + 6, yi, f"{b[1]} ms mean · {b[2]} median", va="center", fontsize=10,
            ha="right" if inside else "left", color=SURFACE if inside else INK2)
ax.axvline(300, color=S2, lw=2)
ax.text(304, -0.45, "300 ms = real time", color=INK2, fontsize=10, va="bottom")
ax.set_yticks(y, [b[0] for b in bars], fontsize=10)
ax.set_xlim(0, 400)
ax.set_xlabel("compute per 300 ms chunk (ms), Apple M3 Pro")
ax.grid(axis="y", visible=False)
ax.set_title("On-device streaming cost", loc="left", fontsize=13, color=INK)
fig.tight_layout()
fig.savefig(OUT / "mac_runtime.png", dpi=160)
plt.close(fig)

for p in pts:
    print(p)
print("written", sorted(x.name for x in OUT.iterdir()))
