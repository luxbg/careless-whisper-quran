"""Cut a whole-surah recording (Taraweeh: [bismillah +] every ayah, no pauses edited in) into ayah clips <= MAX_S
by CTC forced alignment with FastConformer-Quran (quran/align.py), for streaming eval on real recitation.

    python -m quran.align_surah <audio> <surah> <out dir> [--model hf_work/fc/extras/fastconformer-quran-onnx]

Log-probs: the full-context model on 30 s chunks (hop 25 s, keep each chunk's middle), stitched; then one Viterbi
over the whole surah text, so every ayah's place comes from the whole recording. A clip runs from the middle of
the gap before its first word to the middle of the gap after its last word. Ayahs longer than MAX_S are split at
their longest word gap until every part fits. score = mean path log-prob over the clip's frames: low = the audio
does not match the text well (an imam slip, a repeat, a long sustained madd) -> listen to those first.

Writes NNN_AAA[_p].wav + .wrd (word ends), manifest.tsv (eval input, EveryAyah spelling, no bismillah), clips.tsv (file, surah, ayah, part, start_s, end_s, dur_s, score, text), review.mp3
(every clip in order, a beep between) and review_low.mp3 (the 10 lowest-scoring clips).
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from quran.align import BLANK_ID, FRAME_S, FastConformerAligner, ctc_token_spans, normalize_tashkeel_order
from quran.quran_text import _load, bare

SR = 16000
MAX_S = 28.0
CHUNK_S, HOP_S = 30.0, 25.0
ROOT = Path(__file__).resolve().parent.parent


def load_audio(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def long_log_probs(al, x):
    """(T, V) log-probs for any length: 30 s chunks, each contributing its middle (edges have no context)."""
    n_frames = int(len(x) / SR / FRAME_S)
    out, t = None, 0.0
    n_chunks = max(1, int(np.ceil((len(x) / SR - CHUNK_S) / HOP_S)) + 1)
    margin = (CHUNK_S - HOP_S) / 2
    while True:
        a = int(t * SR)
        lp = al.log_probs(x[a:a + int(CHUNK_S * SR)])
        f0 = int(round(t / FRAME_S))
        lo = 0 if t == 0 else int(margin / FRAME_S)
        last = a + int(CHUNK_S * SR) >= len(x)
        hi = len(lp) if last else int((CHUNK_S - margin) / FRAME_S)
        if out is None:
            out = np.zeros((n_frames + 1000, lp.shape[1]), np.float32)  # room for rounding at the end
        out[f0 + lo:f0 + hi] = lp[lo:hi]
        if last:
            return out[:f0 + len(lp)]
        t += HOP_S
        k = int(t / HOP_S)
        if k % 10 == 0:
            print(f"listening {k}/{n_chunks}", flush=True)  # progress for the dashboard


def split_long(words, spans, lo_s, hi_s):
    """[(first word, last word)] parts of one ayah, each <= MAX_S, split at the longest gap between words."""
    if hi_s - lo_s <= MAX_S or len(words) < 2:
        return [(0, len(words) - 1)]
    gaps = [(spans[k + 1][0] - spans[k][1], k) for k in range(len(words) - 1)
            if spans[k][1] - lo_s >= 3 and hi_s - spans[k + 1][0] >= 3]  # no tiny parts
    if not gaps:
        gaps = [(spans[k + 1][0] - spans[k][1], k) for k in range(len(words) - 1)]
    k = max(gaps)[1]
    cut = (spans[k][1] + spans[k + 1][0]) / 2
    left = split_long(words[:k + 1], spans[:k + 1], lo_s, cut)
    right = split_long(words[k + 1:], spans[k + 1:], cut, hi_s)
    return left + [(a + k + 1, b + k + 1) for a, b in right]


def everyayah_words(surah):
    """{ayah: words} in Tanzil "simple" (EveryAyah), the spelling the streaming model was trained on. Same word
    count as the assimilated text (checked per ayah below)."""
    out = {}
    for line in (ROOT / "quran/assets/quran-simple-everyayah.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{surah}|"):
            _, a, t = line.split("|", 2)
            out[int(a)] = t.split()
    return out


def write_manifest(clips, surah, root, path):
    """eval_streaming/eval_detail manifest. The bismillah (ayah 0, and 1:1) is left out of the eval."""
    ea, off, rows = everyayah_words(surah), {}, ["wav_path\ttg_path\traw_text\treciter\tduration\tayah\tpart\tfile\tscore"]
    for c in clips:
        a, n = c["ayah"], len(c["text"].split())
        o = off.get(a, 0)
        off[a] = o + n
        if a == 0 or (surah == 1 and a == 1):
            continue
        if a not in ea:  # 5:31, 17:32, 39:56 are missing from the EveryAyah text
            print(f"no EveryAyah text for {surah}:{a}, clip skipped", flush=True)
            continue
        if surah != 1 and len(ea[a]) != len(texts_words(c, clips)):
            print(f"word count differs {surah}:{a}: simple {len(ea[a])} vs assimilated, ayah skipped", flush=True)
            continue
        ref = " ".join(ea[a][o:o + n])
        stem = c["file"][:-4]
        rows.append(f"{root}/{c['file']}\t{root}/{stem}.wrd\t{ref}\ttaraweeh-1446\t{c['end'] - c['start']:.2f}\t{a}\t"
                    f"{c['part']}\t{c['file']}\t{c['score']:.3f}")
    path.write_text("\n".join(rows) + "\n")


def texts_words(c, clips):
    return [w for d in clips if d["ayah"] == c["ayah"] for w in d["text"].split()]


def mp3(x, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-b:a", "96k", str(path)], input=x.astype(np.float32).tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("surah", type=int)
    ap.add_argument("out")
    ap.add_argument("--model", default=str(ROOT / "hf_work/fc/extras/fastconformer-quran-onnx"))
    ap.add_argument("--bismillah", choices=["auto", "yes", "no"], default="auto",
                    help="auto: yes if the first 20 s (greedy FastConformer) contain بسم")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cuda: FastConformer log-probs on the GPU (onnxruntime-gpu)")
    ap.add_argument("--no-review", action="store_true", help="skip the review mp3s (batch runs)")
    ap.add_argument("--clip-root", default=None, help="manifest.tsv paths: this dir instead of <out> (where the eval runs)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    texts = _load()
    ayahs = [(a, texts[(args.surah, a)]) for a in range(1, 300) if (args.surah, a) in texts]
    al = FastConformerAligner(Path(args.model), device=args.device, threads=args.threads)
    x = load_audio(args.audio)
    bism = args.bismillah == "yes" or (args.bismillah == "auto" and "بسم" in bare(al.transcribe(x[:20 * SR])))
    if bism and args.surah not in (1, 9):  # not every recording has it (041 starts at حم)
        ayahs = [(0, texts[(1, 1)])] + ayahs                 # ayah 0 = the recited bismillah
    lp = long_log_probs(al, x)
    print(f"{len(x) / SR:.0f} s audio, {len(lp)} frames, {len(ayahs)} ayahs", flush=True)

    # tokens of the whole text, and which word / ayah each belongs to
    tok, tok_word, words, word_ayah = [], [], [], []
    for a, text in ayahs:
        for w in text.split():
            ids = al.sp.encode(normalize_tashkeel_order(w.replace("ٰ", "")), out_type=int)
            if al.sp.unk_id() in ids:
                raise ValueError(f"<unk> in {args.surah}:{a} word {w!r}")
            tok += ids
            tok_word += [len(words)] * len(ids)
            words.append(w)
            word_ayah.append(a)
    spans, score, fs = ctc_token_spans(lp, tok, BLANK_ID, frame_scores=True)
    print(f"path score {score:.3f}", flush=True)
    wspan = [[None, None] for _ in words]
    for (f0, f1), w in zip(spans, tok_word):
        wspan[w][0] = f0 if wspan[w][0] is None else wspan[w][0]
        wspan[w][1] = f1
    wspan = [(a * FRAME_S, b * FRAME_S) for a, b in wspan]

    # clip edges: middle of the gap between consecutive words that belong to different clips
    clips = []
    for a, _ in ayahs:
        idx = [k for k in range(len(words)) if word_ayah[k] == a]
        lo, hi = wspan[idx[0]][0], wspan[idx[-1]][1]
        parts = split_long([words[k] for k in idx], [wspan[k] for k in idx], lo, hi)
        for p, (i0, i1) in enumerate(parts):
            clips.append(dict(ayah=a, part=p + 1 if len(parts) > 1 else 0, w0=idx[i0], w1=idx[i1]))
    dur = len(x) / SR
    for k, c in enumerate(clips):
        prev_end = wspan[clips[k - 1]["w1"]][1] if k else 0.0
        next_start = wspan[clips[k + 1]["w0"]][0] if k + 1 < len(clips) else dur
        c["start"] = 0.0 if k == 0 else (prev_end + wspan[c["w0"]][0]) / 2
        c["end"] = dur if k + 1 == len(clips) else (wspan[c["w1"]][1] + next_start) / 2
        f0, f1 = int(c["start"] / FRAME_S), min(len(fs), int(c["end"] / FRAME_S))
        c["score"] = float(fs[f0:f1].mean())
        c["text"] = " ".join(words[c["w0"]:c["w1"] + 1])
        c["file"] = f"{args.surah:03d}_{c['ayah']:03d}" + (f"_{c['part']}" if c["part"] else "") + ".wav"
        sf.write(out / c["file"], x[int(c["start"] * SR):int(c["end"] * SR)], SR)
        # word ends in clip samples, the .wrd format eval_streaming reads for lag
        (out / c["file"]).with_suffix(".wrd").write_text("".join(
            f"{words[k]}\t{int((wspan[k][1] - c['start']) * SR)}\n" for k in range(c["w0"], c["w1"] + 1)))

    rows = ["file\tsurah\tayah\tpart\tstart_s\tend_s\tdur_s\tscore\ttext"]
    rows += [f"{c['file']}\t{args.surah}\t{c['ayah']}\t{c['part']}\t{c['start']:.2f}\t{c['end']:.2f}\t"
             f"{c['end'] - c['start']:.2f}\t{c['score']:.3f}\t{c['text']}" for c in clips]
    (out / "clips.tsv").write_text("\n".join(rows) + "\n")
    beep = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(int(0.12 * SR)) / SR)
    gap = np.zeros(int(0.3 * SR))
    seq = lambda cs: np.concatenate([np.concatenate([x[int(c["start"] * SR):int(c["end"] * SR)], gap, beep, gap])
                                     for c in cs])
    low = sorted(clips, key=lambda c: c["score"])[:10]
    if not args.no_review:
        mp3(seq(clips), out / "review.mp3")
        mp3(seq(low), out / "review_low.mp3")
    write_manifest(clips, args.surah, Path(args.clip_root or out.resolve()), out / "manifest.tsv")
    long_ = [c for c in clips if c["end"] - c["start"] > 30]
    print(f"{len(clips)} clips, max {max(c['end'] - c['start'] for c in clips):.1f} s, {len(long_)} over 30 s")
    print("lowest scores: " + ", ".join(f"{c['file']} {c['score']:.2f}" for c in low))


if __name__ == "__main__":
    main()
