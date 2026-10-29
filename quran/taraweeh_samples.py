"""Pick listening samples from a taraweeh_analysis run: examples of the top letter swaps and tashkeel changes,
the worst clips, missed / extra words, and samples of what was left out (imam repeats, bismillah, neighbour bleed)
so the exclusions can be checked by ear. Writes one JSON (clip audio as mp3 base64) for the samples page.

    python -m quran.taraweeh_samples <analysis.json> <run dir> <out.json>
"""
import base64
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from quran.taraweeh_analysis import ops_for
from quran.scoring import norm


def mp3_b64(wav):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-b:a", "24k", "-f", "mp3", "-"],
                         capture_output=True, check=True).stdout
    return base64.b64encode(out).decode()


def main():
    an, run, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3])
    detail = {c["file"]: c for f in sorted(run.glob("detail-*.json")) for c in json.loads(f.read_text())["clips"]}
    wav = {}
    for line in list(open(run / "manifest.tsv", encoding="utf-8"))[1:]:
        p = line.split("\t")
        wav[p[7]] = p[0]
    errs = an["errors_list"]
    by_id = {e["id"]: e for e in errs}
    sections = []

    def add(key, title, note, items):
        sections.append(dict(key=key, title=title, note=note, items=items))

    # letter swaps: up to 3 examples each, top 12
    add("letters", "Letter swaps", "Bare letters, from wrong-letter substitutions. ∅ = a letter missing or added.",
        [dict(label=f"{d['ref']} → {d['hyp']}", n=d["n"], ids=d["ex"][:3]) for d in an["letters"][:12]])
    marks = defaultdict(list)
    for e in errs:
        if e.get("mark") and e["counted"]:
            marks[e["mark"]].append(e["id"])
    add("tashkeel", "Tashkeel changes", "Letters right, one vowel mark different (first differing letter).",
        [dict(label=d["change"], n=d["n"], ids=marks[d["change"]][:2]) for d in an["marks"][:6]])
    counted = [e for e in errs if e["counted"]]
    add("missed", "Missed words", "Words the model never wrote.",
        [dict(label=e["r"], n=1, ids=[e["id"]]) for e in counted if e["t"] == "del"][:6])
    add("extra", "Extra words", "Words the model added that are not an imam repeat or the next ayah.",
        [dict(label=e["h"], n=1, ids=[e["id"]]) for e in counted if e["t"] == "ins"][:8])
    worst = sorted((c for c in an["clip_rows"] if c["errors"]), key=lambda c: (-c["errors"], -c["errors"] / c["words"]))[:15]
    add("worst", "Worst clips", "Most model word errors in one clip.",
        [dict(label=f"{c['errors']} errors in {c['words']} words", n=c["errors"],
              ids=[e["id"] for e in counted if e["file"] == c["file"]][:1] or [c["file"] + "#0"], clip=c["file"]) for c in worst])
    left = [e for e in errs if not e["counted"]]
    pick = lambda cls, k: [dict(label=e["h"], n=1, ids=[e["id"]]) for e in left if e["cls"] == cls][:k]
    add("excluded", "Left out of the counts: check these",
        "Each of these was judged not to be a model error. If one actually is, send me its id and it will be counted.",
        pick("repeat", 5) + pick("bismillah", 3) + pick("boundary", 4) + pick("cut", 3))

    files = {i.split("#")[0] for s in sections for it in s["items"] for i in it["ids"]} | \
            {it["clip"] for s in sections for it in s["items"] if it.get("clip")}
    aw = {}
    for line in (Path(__file__).parent / "assets/quran-simple-everyayah.txt").read_text(encoding="utf-8").splitlines():
        if line[:1].isdigit():
            su, ay, t = line.split("|", 2)
            aw[(int(su), int(ay))] = norm(t).split()
    clips = {}
    for f in sorted(files):
        c = detail.get(f)
        if not c:
            continue
        ops, _, _ = ops_for(c, aw.get((c["surah"], c["ayah"]), []), aw.get((c["surah"], c["ayah"] - 1), []),
                            aw.get((c["surah"], c["ayah"] + 1), []))
        clips[f] = dict(file=f, surah=c["surah"], ayah=c["ayah"], part=c["part"], dur=round(c["dur"], 2),
                        ref=c["ref"], hyp=c["hyp"], ends=[round(x, 2) for x in c["word_ends"]],
                        ops=[dict(t=t, r=" ".join(r), h=" ".join(h), i0=i0, cls=cls) for t, r, h, i0, cls in ops],
                        audio=mp3_b64(wav[f]))
    meta = {k: an[k] for k in ("clips", "words", "errors", "wer", "cer", "wer_raw", "classes", "position",
                               "restart_words", "repeats", "boundary", "bismillah")}
    out.write_text(json.dumps(dict(meta=meta, sections=sections, errors={i: by_id[i] for s in sections for it in s["items"]
                                                                          for i in it["ids"] if i in by_id},
                                   clips=clips), ensure_ascii=False))
    print(f"{len(clips)} clips, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
