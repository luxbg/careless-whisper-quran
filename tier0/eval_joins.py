"""Align a long-form transcript to the Quran text of one surah and list every difference (inserted / dropped /
changed word) with the words around it. Doubled or dropped words at window joins show up here.

    python tier0/eval_joins.py tier0/out/t180.txt 41
"""
import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def skel(w: str) -> str:
    out = []
    for ch in w:
        o = ord(ch)
        if 0x0610 <= o <= 0x061A or 0x064B <= o <= 0x065F or o == 0x0670 or 0x06D6 <= o <= 0x06ED or o == 0x0640:
            continue
        out.append("ا" if ch in "ءآأؤإئٱ" else "ي" if ch == "ى" else "ه" if ch == "ة" else ch)
    return "".join(out)


def surah_words(n: int):
    words = []
    for line in (ROOT / "quran/assets/quran-simple-everyayah.txt").read_text(encoding="utf-8").splitlines():
        if line[:1].isdigit():
            s, a, text = line.split("|", 2)
            if int(s) == n:
                words += [(int(a), w) for w in text.split()]
    return words


def main():
    hyp = Path(sys.argv[1]).read_text(encoding="utf-8").split()
    jp = Path(sys.argv[1]).with_suffix(".json")
    joins = __import__("json").loads(jp.read_text()) if jp.exists() else []
    ref = surah_words(int(sys.argv[2]))
    h, r = [skel(w) for w in hyp], [skel(w) for _, w in ref]
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    # restrict the reference to the span the hypothesis actually covers
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
    lo, hi = blocks[0].a, blocks[-1].a + blocks[-1].size
    sm = difflib.SequenceMatcher(None, r[lo:hi], h, autojunk=False)
    ins = dele = rep = 0
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            continue
        ctx = " ".join(hyp[max(0, b0 - 3): b0])
        near = [h for h in joins if b0 - 2 <= h["word_index"] <= b1 + 1]
        if near:
            ctx += f"   <== JOIN at {near[0]['at']:.0f}s agree {near[0]['score']}{' FORCED' if near[0]['forced'] else ''}"
        print(f"{tag:8s} ref[{ref[lo + a0][0] if a0 < hi - lo else '?'}] '{' '.join(w for _, w in ref[lo + a0: lo + a1])}'"
              f"  hyp '{' '.join(hyp[b0:b1])}'   after: {ctx}")
        ins += (b1 - b0) if tag == "insert" else 0
        dele += (a1 - a0) if tag == "delete" else 0
        rep += max(a1 - a0, b1 - b0) if tag == "replace" else 0
    print(f"\njoins {len(joins)} ({sum(h['forced'] for h in joins)} forced)\nref words {hi - lo}, hyp words {len(hyp)}: inserted {ins}, dropped {dele}, changed {rep}"
          f"  word accuracy vs text {sm.ratio():.3f}")


if __name__ == "__main__":
    main()
