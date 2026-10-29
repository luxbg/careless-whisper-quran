"""Error analysis of the whole-Taraweeh streaming eval (vast/taraweeh_all.sh -> runs/taraweeh/detail-*.json).

    python -m quran.taraweeh_analysis runs/taraweeh [--exclude ids.txt] [--out analysis.json] [--summary]

Per clip the final streamed text is aligned to the ayah text word by word. Left out of every count:
  - muqatta'at at a surah's opening (الم, حم, طه, يس, ص, ق, ن ...): their ref words, and anything the model wrote
    before the first real word (it often writes a bismillah there);
  - the imam's repeats (an inserted phrase the ayah already contains: the model heard it right);
  - a lone extra word at the edge of a split ayah's part (the half of a word the split cut through);
  - clips listed in --exclude (one clip file or error id per line), for clips/errors judged wrong by ear.
Every error gets an id "<clip file>#<n>" so it can be listened to and excluded.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jiwer
import Levenshtein

from quran.scoring import collapse, norm, skeleton

MUQ = {skeleton(w) for w in "الم المص الر المر كهيعص طه طسم طس يس ص حم عسق ق ن".split()}
DIAC = re.compile("[ً-ْٰ]")
NOT_MODEL = {"repeat", "cut", "boundary", "bismillah"}
BISMILLAH = "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ".split()


def near(a, b):
    """Two word spans read the same, allowing a letter or two (a re-recited phrase is decoded a bit differently)."""
    a, b = skeleton(" ".join(a)), skeleton(" ".join(b))
    return Levenshtein.distance(a, b) <= max(1, int(0.3 * len(b)))


def is_repeat(words, ayah_words):
    k = len(words)
    return any(near(words, ayah_words[i:i + k]) for i in range(len(ayah_words) - k + 1))


def is_boundary(words, prev_words, next_words):
    """Extra words at a clip edge that are the neighbouring ayah's (its audio bled across the cut)."""
    k = len(words)
    return (len(next_words) >= k and near(words, next_words[:k])) or (len(prev_words) >= k and near(words, prev_words[-k:]))


def classify(r, h):
    rs, hs = " ".join(r), " ".join(h)
    if rs.replace(" ", "") == hs.replace(" ", ""):
        return "spacing"
    if skeleton(rs).replace(" ", "") == skeleton(hs).replace(" ", ""):
        return "tashkeel"
    return "letter"


def ops_for(c, ayah_words, prev_words=(), next_words=()):
    """[(type, ref words, hyp words, ref index of first word, class)] with the exclusions applied, and the number of
    ref words scored."""
    rw, hw = norm(c["ref"]).split(), norm(c["hyp"]).split()
    lead_drop = False
    if (c["ayah"] == 1 or (c["surah"] == 42 and c["ayah"] == 2)) and c["part"] <= 1:
        n_muq = 0
        while n_muq < len(rw) and skeleton(rw[n_muq]) in MUQ:
            n_muq += 1
        rw, lead_drop = rw[n_muq:], n_muq > 0
    if not rw:
        return [], 0, 0
    # the imam going back over a phrase: the project's restart detector (scoring.collapse) drops the copy
    h0 = len(hw)
    hw = collapse(" ".join(hw), " ".join(rw))[0].split() if hw else hw
    restarted = h0 - len(hw)
    out = []
    for a in jiwer.process_words(" ".join(rw), " ".join(hw) or "∅").alignments[0]:
        r, h = rw[a.ref_start_idx:a.ref_end_idx], (hw[a.hyp_start_idx:a.hyp_end_idx] if hw else [])
        t = {"equal": "eq", "substitute": "sub", "delete": "del", "insert": "ins"}[a.type]
        if lead_drop and t == "ins" and a.ref_start_idx == 0:
            continue  # what the model wrote for the muqatta'at (letters, a bismillah)
        out.append((t, r, h, a.ref_start_idx))
    if c["ayah"] == 1 and out and out[0][0] == "ins" and near(out[0][2][-4:], BISMILLAH):
        out[0] = ("bism", [], out[0][2], 0)  # a recited bismillah the cut left in ayah 1 (left out of the eval)
    res = []
    for k, (t, r, h, i0) in enumerate(out):
        if t == "eq":
            res.append(("eq", r, h, i0, None))
            continue
        if t == "bism":
            t, cls = "ins", "bismillah"
        elif t == "ins" and is_repeat(h, ayah_words):
            cls = "repeat"
        elif t == "ins" and k in (0, len(out) - 1) and is_boundary(h, list(prev_words), list(next_words)):
            cls = "boundary"
        elif t == "ins" and c["part"] > 0 and k in (0, len(out) - 1) and len(h) == 1:
            cls = "cut"
        elif t == "sub":
            cls = classify(r, h)
        else:
            cls = t  # missed (del) / extra (ins) words
        res.append((t, r, h, i0, cls))
    return res, len(rw), restarted


def diac_diff(r, h):
    """What changed in a tashkeel-only error, as (ref marks, hyp marks) on the first differing letter."""
    lr, lh = re.findall(r"(\S)([ً-ْٰ]*)", r), re.findall(r"(\S)([ً-ْٰ]*)", h)
    for (a, ma), (b, mb) in zip(lr, lh):
        if ma != mb:
            return a, ma or "∅", mb or "∅"
    return None


NAMES = {"َ": "fatha", "ُ": "damma", "ِ": "kasra", "ْ": "sukun", "ّ": "shadda",
         "ً": "tanwin fath", "ٌ": "tanwin damm", "ٍ": "tanwin kasr", "ٰ": "dagger alif", "∅": "none"}


def mark_name(m):
    return "+".join(NAMES.get(ch, ch) for ch in m) if m != "∅" else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--exclude", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--summary", action="store_true", help="print the headline numbers only")
    args = ap.parse_args()
    clips = [c for f in sorted(args.run.glob("detail-*.json")) for c in json.loads(f.read_text())["clips"]]
    scores = {}
    man = args.run / "manifest.tsv"
    if man.exists():
        for line in list(open(man, encoding="utf-8"))[1:]:
            p = line.rstrip("\n").split("\t")
            scores[p[7]] = float(p[8])
    excl = set(args.exclude.read_text().split()) if args.exclude and args.exclude.exists() else set()
    clips = [c for c in clips if c["file"] not in excl]
    # whole-ayah text (all parts of a split ayah, neighbours of every clip) from the reference itself
    ayah_words = {}
    for line in (Path(__file__).parent / "assets/quran-simple-everyayah.txt").read_text(encoding="utf-8").splitlines():
        if line[:1].isdigit():
            su, ay, t = line.split("|", 2)
            ayah_words[(int(su), int(ay))] = norm(t).split()
    for c in clips:
        ayah_words.setdefault((c["surah"], c["ayah"]), norm(c["ref"]).split())

    errs, per_surah = [], defaultdict(lambda: [0, 0, 0, 0])  # words, model word errors, ref chars, char edits
    tot_words = tot_err = tot_chars = tot_cedits = raw_err = n_restart_words = 0
    pos = Counter()
    clip_rows = []
    for c in clips:
        prev_w = ayah_words.get((c["surah"], c["ayah"] - 1), [])
        next_w = ayah_words.get((c["surah"], c["ayah"] + 1), [])
        ops, nref, restarted = ops_for(c, ayah_words[(c["surah"], c["ayah"])], prev_w, next_w)
        n_restart_words += restarted
        if nref == 0:
            continue  # the whole clip was muqatta'at
        n = 0
        ref_kept = " ".join(w for t, r, h, i0, cls in ops for w in r)  # muqatta'at already out
        hyp_model = " ".join(w for t, r, h, i0, cls in ops if cls not in NOT_MODEL for w in h)
        cedits = Levenshtein.distance(ref_kept, hyp_model)
        e_clip = 0
        for t, r, h, i0, cls in ops:
            if t == "eq":
                continue
            w = max(len(r), len(h)) if t == "sub" else len(r) + len(h)
            raw_err += w
            if cls in NOT_MODEL:
                errs.append(dict(id=f"{c['file']}#{n}", file=c["file"], surah=c["surah"], ayah=c["ayah"], t=t,
                                 cls=cls, r=" ".join(r), h=" ".join(h), i0=i0, counted=False))
                n += 1
                continue
            id_ = f"{c['file']}#{n}"
            n += 1
            if id_ in excl:
                continue
            e_clip += w
            where = "first" if i0 == 0 else "last" if i0 + max(1, len(r)) >= nref else "middle"
            pos[where] += w
            e = dict(id=id_, file=c["file"], surah=c["surah"], ayah=c["ayah"], part=c["part"], t=t, cls=cls,
                     r=" ".join(r), h=" ".join(h), i0=i0, words=w, where=where, align_score=scores.get(c["file"]), counted=True)
            if cls == "tashkeel" and len(r) == len(h) == 1:
                d = diac_diff(r[0], h[0])
                if d:
                    e["mark"] = f"{mark_name(d[1])} → {mark_name(d[2])}"
            if cls == "letter":
                kr, kh = skeleton(" ".join(r)).replace(" ", ""), skeleton(" ".join(h)).replace(" ", "")
                e["letters"] = [((kr[sp] if tag != "insert" else "∅"), (kh[dp] if tag != "delete" else "∅"))
                                for tag, sp, dp in Levenshtein.editops(kr, kh)]
            errs.append(e)
        tot_words += nref
        tot_err += e_clip
        tot_chars += len(ref_kept)
        tot_cedits += cedits
        s = per_surah[c["surah"]]
        s[0] += nref
        s[1] += e_clip
        s[2] += len(ref_kept)
        s[3] += cedits
        clip_rows.append(dict(file=c["file"], surah=c["surah"], ayah=c["ayah"], part=c["part"], words=nref,
                              errors=e_clip, ref=c["ref"], hyp=c["hyp"], align_score=scores.get(c["file"]),
                              dur=round(c["dur"], 2)))

    counted = [e for e in errs if e["counted"]]
    cls = Counter()
    for e in counted:
        cls[e["cls"]] += e["words"]
    letters = Counter((a, b) for e in counted if e["cls"] == "letter" and e["t"] == "sub" for a, b in e["letters"])
    letter_ex = defaultdict(list)
    for e in counted:
        if e["cls"] == "letter" and e["t"] == "sub":
            for p in set(e["letters"]):
                letter_ex[p].append(e["id"])
    marks = Counter(e["mark"] for e in counted if e.get("mark"))
    pairs = Counter((e["r"], e["h"]) for e in counted if e["t"] == "sub")
    pair_ex = defaultdict(list)
    for e in counted:
        if e["t"] == "sub":
            pair_ex[(e["r"], e["h"])].append(e["id"])
    missed = Counter(e["r"] for e in counted if e["t"] == "del")
    extra = Counter(e["h"] for e in counted if e["t"] == "ins")
    wrong_words = Counter(skeleton(w) for e in counted if e["t"] in ("sub", "del") for w in e["r"].split())
    ref_counts = Counter(skeleton(w) for c in clip_rows for w in norm(c["ref"]).split())

    report = dict(
        clips=len(clip_rows), words=tot_words, errors=tot_err,
        wer=round(tot_err / max(1, tot_words), 5), cer=round(tot_cedits / max(1, tot_chars), 5),
        wer_raw=round(raw_err / max(1, tot_words), 5),
        excluded=sorted(excl), classes=dict(cls), position=dict(pos),
        letters=[dict(ref=a, hyp=b, n=n, ex=letter_ex[(a, b)][:12]) for (a, b), n in letters.most_common(40)],
        marks=[dict(change=k, n=n) for k, n in marks.most_common(20)],
        pairs=[dict(ref=a, hyp=b, n=n, ex=pair_ex[(a, b)][:8]) for (a, b), n in pairs.most_common(60)],
        missed=missed.most_common(30), extra=extra.most_common(30),
        hardest_words=[dict(word=w, wrong=n, seen=ref_counts[w], rate=round(n / ref_counts[w], 3))
                       for w, n in wrong_words.most_common(60) if ref_counts[w] >= 3][:40],
        surahs=[dict(surah=k, words=v[0], errors=v[1], wer=round(v[1] / max(1, v[0]), 4),
                     cer=round(v[3] / max(1, v[2]), 4)) for k, v in sorted(per_surah.items())],
        repeats=len([e for e in errs if e["cls"] == "repeat"]), restart_words=n_restart_words,
        boundary=len([e for e in errs if e["cls"] == "boundary"]),
        bismillah=len([e for e in errs if e["cls"] == "bismillah"]),
        errors_list=errs, clip_rows=clip_rows)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False))
    print(f"clips {report['clips']}  words {tot_words}  model WER {report['wer']:.2%}  CER {report['cer']:.2%}  "
          f"raw WER {report['wer_raw']:.2%}  imam repeats: {report['restart_words']} words collapsed + {report['repeats']} spans  "
          f"bled from next/prev ayah {report['boundary']}  bismillah left in ayah 1: {report['bismillah']}")
    print("by type (words):", dict(cls), " position:", dict(pos))
    if not args.summary:
        print("top letter swaps:", ", ".join(f"{d['ref']}→{d['hyp']} {d['n']}" for d in report["letters"][:15]))
        print("top tashkeel:", ", ".join(f"{d['change']} {d['n']}" for d in report["marks"][:8]))
        print("top word pairs:", " | ".join(f"{d['ref']}→{d['hyp']} {d['n']}" for d in report["pairs"][:12]))


if __name__ == "__main__":
    main()
