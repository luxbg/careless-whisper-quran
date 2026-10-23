"""Tanzil "simple-assimilated" ayah text, looked up by an EveryAyah clip's own text.

EveryAyah's `text` field is Tanzil "simple" (no idgham/iqlab shaddas) and the
dataset has no surah/ayah columns. FastConformer-Quran was trained on the
assimilated spelling, and forced alignment is one global DP: a single token the
model never emits misaligns every word after it. So each clip is matched to its
ayah by bare letters (diacritics stripped) and aligned with the assimilated text;
word i of the assimilated text is word i of the clip text (checked: identical
word counts on every matched clip).

Bismillah handling mirrors ~/Work/tarteel/quran_text.py: Tanzil embeds it in
ayah 1 of every surah except 1 and 9, EveryAyah clips do not.
"""
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TEXT_PATH = Path(__file__).resolve().parent / "assets" / "quran-simple-assimilated.txt"
SURAHS_WITHOUT_BISMILLAH_PREFIX = {1, 9}

# waqf marks, rub-el-hizb, sajdah: not phonetic, not in the FastConformer vocab
_NON_PHONETIC = re.compile("[ۖ-ۜ۞۩]")
_DIACRITICS = re.compile("[ً-ْٰـ]")


def bare(text: str) -> str:
    return re.sub(r"\s+", " ", _DIACRITICS.sub("", _NON_PHONETIC.sub("", text))).strip()


def _load(path: Path = TEXT_PATH) -> Dict[Tuple[int, int], str]:
    raw: Dict[Tuple[int, int], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or not line[0].isdigit():
            continue
        surah, ayah, text = line.split("|", 2)
        raw[(int(surah), int(ayah))] = text

    bismillah = raw[(1, 1)].split(" ")
    texts = {}
    for (surah, ayah), text in raw.items():
        if ayah == 1 and surah not in SURAHS_WITHOUT_BISMILLAH_PREFIX:
            words = text.split(" ")
            if words[1:4] != bismillah[1:4]:
                raise AssertionError(f"expected Bismillah prefix on {surah}:1, got {text[:50]!r}")
            text = " ".join(words[4:])
        texts[(surah, ayah)] = re.sub(r"\s+", " ", _NON_PHONETIC.sub("", text)).strip()
    return texts


class AyahIndex:
    def __init__(self, path: Path = TEXT_PATH):
        self.texts = _load(path)
        self._by_bare: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for key, text in self.texts.items():
            self._by_bare[bare(text)].append(key)

    def assimilated_for(self, clip_text: str) -> Optional[str]:
        """Assimilated spelling of the ayah whose letters equal clip_text's, or
        None (a handful of clips use a different letter spelling). Repeated
        ayahs (e.g. 55:13) share text, so any match is fine."""
        keys = self._by_bare.get(bare(clip_text))
        if not keys:
            return None
        text = self.texts[keys[0]]
        return text if len(text.split()) == len(clip_text.split()) else None
