"""Rolling-window cut finder prototype (energy only, no model).
Window grows from its start; once it reaches LOOK_FROM s, search [start+LOOK_FROM, start+HARD] for a cut:
  1. silence: longest run below threshold >= MIN_SIL s -> cut at its middle
  2. dip: quietest 200 ms point in the range (stands in for 'gap between committed words')
Writes window clips, cut clips (2 s | beep | 2 s) and a plot."""
import sys, pathlib
import numpy as np, soundfile as sf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SR, HOP, WIN = 16000, 160, 400
LOOK_FROM, HARD, MIN_SIL = 20.0, 28.0, 0.15

wav, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
x, sr = sf.read(wav, dtype="float32"); assert sr == SR
n = 1 + (len(x) - WIN) // HOP
frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
db = 10 * np.log10((frames ** 2).mean(1) + 1e-10)
sm = np.convolve(db, np.ones(20) / 20, mode="same")  # 200 ms smoothing for dip
floor, loud = np.percentile(db, 10), np.percentile(db, 90)
thr = floor + max(6.0, 0.25 * (loud - floor))
t = lambda f: f * HOP / SR
fr = lambda s: int(round(s * SR / HOP))

# silence runs
quiet = np.convolve(db < thr, np.ones(5) / 5, mode="same") > 0.5
runs, i = [], 0
while i < n:
    if quiet[i]:
        j = i
        while j < n and quiet[j]: j += 1
        if t(j - i) >= MIN_SIL: runs.append((t(i), t(j)))
        i = j
    else: i += 1

dur, start, cuts = len(x) / SR, 0.0, []
while dur - start > HARD:
    lo, hi = start + LOOK_FROM, start + HARD
    cand = [(b - a, (a + b) / 2) for a, b in runs if lo <= (a + b) / 2 <= hi]
    if cand:
        length, c = max(cand)
        kind = f"silence {length * 1000:.0f}ms"
    else:
        f = fr(lo) + int(np.argmin(sm[fr(lo):fr(hi)]))
        c, kind = t(f), f"dip {sm[f] - floor:+.1f}dB over floor"
    cuts.append((c, kind)); start = c

bounds = [0.0] + [c for c, _ in cuts] + [dur]
beep = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(int(0.12 * SR)) / SR).astype("float32")
for k in range(len(bounds) - 1):
    a, b = bounds[k], bounds[k + 1]
    sf.write(out / f"win{k + 1:02d}_{a:06.2f}-{b:06.2f}.wav", x[int(a * SR):int(b * SR)], SR)
for k, (c, kind) in enumerate(cuts):
    s = int(c * SR)
    sf.write(out / f"cut{k + 1:02d}_at_{c:06.2f}.wav",
             np.concatenate([x[max(0, s - 2 * SR):s], beep, x[s:s + 2 * SR]]), SR)
    print(f"cut{k + 1:02d}  {c:7.2f}s  len {c - bounds[k]:5.2f}s  {kind}")
print(f"last window {bounds[-2]:.2f}-{dur:.2f} ({dur - bounds[-2]:.2f}s)  thr {thr:.1f}dB floor {floor:.1f} loud {loud:.1f}")

fig, ax = plt.subplots(figsize=(min(60, dur / 2), 3.5))
ax.plot(t(np.arange(n)), db, lw=0.4, color="0.5")
ax.axhline(thr, color="tab:blue", lw=0.8, ls="--")
for a, b in runs: ax.axvspan(a, b, color="tab:blue", alpha=0.15)
for c, kind in cuts:
    ax.axvline(c, color="tab:green" if kind.startswith("sil") else "tab:red", lw=1.5)
    ax.text(c, loud + 3, f"{c:.1f}", ha="center", fontsize=7)
ax.set_xlim(0, dur); ax.set_xlabel("s"); ax.set_ylabel("dB")
fig.tight_layout(); fig.savefig(out / "cuts.png", dpi=110)
