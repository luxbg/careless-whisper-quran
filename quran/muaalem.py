"""Muaalem (obadx/muaalem-annotated-v3) segment labels in the EveryAyah spelling the model writes.

Muaalem segments carry `start_span` / `end_span` = (surah, ayah, uthmani word index), end exclusive, indexing
the words of quran-transcript's `quran-uthmani-imlaey-map.json` (checked: all 1,249 Quran segments of one
moshaf_0.0 shard reproduce their `imlaey` text). Its imlaey spelling differs from EveryAyah's Tanzil "simple"
(dagger alef, idgham shaddas, missing sukuns, «كَيْ لَا» vs «كَيْلَا»), but the bare letters of every ayah are
identical (6,066 of 6,066 checked before the long ayat were added), so word boundaries map through letter offsets.

Assets (built once by `python -m quran.muaalem build ...`, committed):
  quran-simple-everyayah.txt  surah|ayah|text, EveryAyah spelling (from tarteel-ai/everyayah clip texts, incl.
                              clips > 30 s), 6,233 ayat; 5:31, 17:32, 39:56 have no clip text (map "_missing")
  muaalem-word-map.json       "s|a" -> per uthmani word: index of the EveryAyah word it starts, -1 if it starts
                              mid-word (a segment cut there can't be labeled and is skipped)

Non-Quran parts: bismillah-only segments get the EveryAyah 1:1 text; isti'adha the fixed text below;
segments with sadaka are dropped (user decision 2026-10-25).
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ASSETS = Path(__file__).resolve().parent / "assets"
TEXT_PATH = ASSETS / "quran-simple-everyayah.txt"
MAP_PATH = ASSETS / "muaalem-word-map.json"

ISTIADHA = "أَعُوذُ بِاللَّهِ مِنَ الشَّيْطَانِ الرَّجِيمِ"
_LETTERS_ONLY = re.compile(r"[\sً-ٰٟۖ-ۭـ]")


def letters(text: str) -> str:
    return _LETTERS_ONLY.sub("", text)


def load_text(path: Path = TEXT_PATH) -> Dict[Tuple[int, int], str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s, a, t = line.split("|", 2)
        out[(int(s), int(a))] = t
    return out


class MuaalemLabeler:
    def __init__(self):
        self.text = load_text()
        self.words = {k: v.split() for k, v in self.text.items()}
        raw = json.loads(MAP_PATH.read_text())
        self.missing = {tuple(k) for k in raw.pop("_missing", [])}
        self.map = {tuple(map(int, k.split("|"))): v for k, v in raw.items()}
        self.order = sorted(self.text)
        self.bismillah = self.text[(1, 1)]

    def _index(self, key, u: int) -> Optional[int]:
        m = self.map[key]
        return len(self.words[key]) if u >= len(m) else (m[u] if m[u] >= 0 else None)

    def quran_words(self, start: dict, end: dict) -> Optional[List[Tuple[Tuple[int, int], int]]]:
        """[(ayah key, EveryAyah word index)] covered by the span, or None if a cut falls mid-word."""
        a = (int(start["sura_idx"]), int(start["aya_idx"]))
        b = (int(end["sura_idx"]), int(end["aya_idx"]))
        if a not in self.map or b not in self.map or b < a or any(a <= k <= b for k in self.missing):
            return None
        out = []
        for key in self.order[self.order.index(a):self.order.index(b) + 1]:
            lo = self._index(key, int(start["uthmani"])) if key == a else 0
            hi = self._index(key, int(end["uthmani"])) if key == b else len(self.words[key])
            if lo is None or hi is None or hi < lo:
                return None
            out += [(key, j) for j in range(lo, hi)]
        return out

    def label(self, row: dict) -> Tuple[Optional[str], str]:
        """(text or None, reason). Text = isti'adha? + bismillah? + Quran words, EveryAyah spelling."""
        if row["has_sadaka"]:
            return None, "sadaka"
        parts = []
        if row["has_istiaatha"]:
            parts.append(ISTIADHA)
        if row["has_bismillah"]:
            parts.append(self.bismillah)
        if row["has_quran"]:
            if not row.get("start_span") or not row.get("end_span"):
                return None, "no_span"
            ws = self.quran_words(row["start_span"], row["end_span"])
            if not ws:
                return None, "mid_word_or_bad_span"
            quran = " ".join(self.words[k][j] for k, j in ws)
            # 23 of 286,564 segments: the span disagrees with the segment's own text (a word more or less)
            if not letters(quran) or not letters(row.get("imlaey") or "").endswith(letters(quran)):
                return None, "span_text_mismatch"
            parts.append(quran)
        if not parts:
            return None, "empty"
        return " ".join(parts), "ok"


def build(map_json: Path, ea_keyed: Path):
    """map_json: quran-transcript's quran-script/quran-uthmani-imlaey-map.json; ea_keyed: {"s|a": EveryAyah text}."""
    ea = {tuple(map(int, k.split("|"))): v for k, v in json.loads(ea_keyed.read_text()).items()}
    sura = json.loads(map_json.read_text())["quran"]["sura"]
    rasm = {(int(s["@index"]), int(a["@index"])): a["rasm_map"] for s in sura for a in s["aya"]}
    assert len(rasm) == 6236 and set(ea) <= set(rasm), (len(ea), len(rasm))
    missing = sorted(set(rasm) - set(ea))  # no EveryAyah text found (segments touching them are skipped)
    wmap, mid, mismatch = {}, 0, []
    for key in sorted(ea):
        im = [letters(w["@imlaey"]) for w in rasm[key]]
        ew = [letters(w) for w in ea[key].split()]
        if "".join(im) != "".join(ew):
            mismatch.append(key)
            continue
        starts, off = {}, 0
        for j, w in enumerate(ew):
            starts[off] = j
            off += len(w)
        row, off = [], 0
        for w in im:
            row.append(starts.get(off, -1))
            mid += off not in starts
            off += len(w)
        wmap[f"{key[0]}|{key[1]}"] = row
    if mismatch:
        sys.exit(f"letters differ on {len(mismatch)} ayat, e.g. {mismatch[:10]}")
    TEXT_PATH.write_text("".join(f"{s}|{a}|{ea[(s, a)]}\n" for s, a in sorted(ea)), encoding="utf-8")
    wmap["_missing"] = [list(k) for k in missing]
    MAP_PATH.write_text(json.dumps(wmap, separators=(",", ":")))
    print(f"ayat {len(ea)}, missing {missing}, uthmani words starting mid EveryAyah word: {mid}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--map-json", type=Path, required=True)
    b.add_argument("--ea-keyed", type=Path, required=True)
    args = ap.parse_args()
    build(args.map_json, args.ea_keyed)


if __name__ == "__main__":
    main()
