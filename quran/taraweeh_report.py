"""Per-clip error breakdown of an eval_detail run (Taraweeh surah) -> one JSON the review page embeds.

    python -m quran.taraweeh_report <detail.json> <clips dir> <out.json>

Per clip: aligned ref/hyp word ops (equal / sub / del / ins, each error classed spacing / tashkeel / letter / repeat = an inserted phrase its ayah already has, i.e. the imam re-recited it / cut = a lone extra word at a split part's edge),
the partial text after every chunk, per-word stable lag, and the clip audio as a small mp3 (base64).
"""
import base64
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import jiwer

from quran.scoring import classify, norm, skeleton


def is_repeat(words, ref_words):
    """Inserted words that the clip's own text already has, in order: the imam re-reciting a phrase."""
    k, r = [skeleton(w) for w in words], [skeleton(w) for w in ref_words]
    return any(r[i:i + len(k)] == k for i in range(len(r) - len(k) + 1))


def word_ops(ref, hyp, ayah_words, split=False):
    rw, hw = norm(ref).split(), norm(hyp).split()
    if not hw:
        return [dict(t="del", r=" ".join(rw), h="", cls="letter")]
    ops = []
    for c in jiwer.process_words(" ".join(rw), " ".join(hw)).alignments[0]:
        r, h = rw[c.ref_start_idx:c.ref_end_idx], hw[c.hyp_start_idx:c.hyp_end_idx]
        if c.type == "equal":
            ops += [dict(t="eq", r=w, h=w) for w in r]
            continue
        t = {"substitute": "sub", "delete": "del", "insert": "ins"}[c.type]
        cls = "repeat" if t == "ins" and is_repeat(h, ayah_words) else next(iter(classify(" ".join(r), " ".join(h))[0]), "letter")
        ops.append(dict(t=t, r=" ".join(r), h=" ".join(h), cls=cls))
    # a lone extra word at the very edge of a split ayah's part: the tail of a word the split cut through
    if split:
        for k in (0, len(ops) - 1):
            o = ops[k]
            if o["t"] == "ins" and o["cls"] != "repeat" and len(o["h"].split()) == 1:
                o["cls"] = "cut"
    return ops


NOT_MODEL = {"repeat", "cut"}  # the imam's repeat transcribed correctly / audio of a split word


def mp3_b64(wav):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-b:a", "40k", "-f", "mp3", "-"],
                         capture_output=True, check=True).stdout
    return base64.b64encode(out).decode()


def main():
    detail, clips_dir, out = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
    rows, refs, hyps, hyps_nr, classes, pairs = [], [], [], [], Counter(), Counter()
    ayah_words = {}  # a split ayah's repeat can cross its parts
    for c in detail["clips"]:
        ayah_words.setdefault(c["ayah"], []).extend(norm(c["ref"]).split())
    for c in detail["clips"]:
        ops = word_ops(c["ref"], c["hyp"], ayah_words[c["ayah"]], split=c["part"] > 0)
        for o in ops:
            if o["t"] == "eq":
                continue
            classes[o["cls"]] += max(len(o["r"].split()), len(o["h"].split()))
            if o["t"] == "sub" and o["cls"] == "letter":   # which letters get swapped (insertions say little)
                pairs.update({f"{a or '∅'}→{b or '∅'}": n for (a, b), n in classify(o["r"], o["h"])[1].items()})
        refs.append(norm(c["ref"]))
        hyps.append(norm(c["hyp"]))
        # the same hypothesis without the imam's repeats, for a WER that only counts the model
        hyps_nr.append(" ".join(o["h"] for o in ops if not (o["t"] == "ins" and o["cls"] in NOT_MODEL) and o["h"]))
        lags = [x for x in c["stable_lag"] if x is not None]
        # keep only chunks where the partial changed (the timeline on the page)
        steps, last = [], None
        for t, ms, s in c["steps"]:
            if s != last:
                steps.append([t, s])
                last = s
        rows.append(dict(file=c["file"], ayah=c["ayah"], part=c["part"], dur=round(c["dur"], 2), ref=c["ref"],
                         hyp=c["hyp"], ops=ops, errors=sum(o["t"] != "eq" and o.get("cls") not in NOT_MODEL for o in ops),
                         repeats=sum(o.get("cls") == "repeat" for o in ops),
                         words=len(c["ref"].split()), wer=round(jiwer.wer(norm(c["ref"]), norm(c["hyp"]) or "∅"), 4),
                         lag_med=round(sorted(lags)[len(lags) // 2], 2) if lags else None,
                         never_stable=sum(x is None for x in c["stable_lag"]), steps=steps,
                         ends=[round(e, 2) for e in c["word_ends"]], audio=mp3_b64(clips_dir / c["file"])))
    report = dict(surah=41, name="فصلت", chunk_ms=detail["chunk_ms"], ckpt=Path(detail["lora"]).name,
                  wer=round(jiwer.wer(refs, hyps), 4), cer=round(jiwer.cer(refs, hyps), 4),
                  wer_model=round(jiwer.wer(refs, hyps_nr), 4), cer_model=round(jiwer.cer(refs, hyps_nr), 4),
                  clips=len(rows), words=sum(r["words"] for r in rows), classes=dict(classes),
                  pairs=pairs.most_common(15), rows=rows)
    out.write_text(json.dumps(report, ensure_ascii=False))
    print(f"wer {report['wer']} cer {report['cer']} without repeats {report['wer_model']} {report['cer_model']} classes {dict(classes)} clips with errors "
          f"{sum(r['errors'] > 0 for r in rows)}/{len(rows)}, repeats in {sum(r['repeats'] > 0 for r in rows)}; {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
