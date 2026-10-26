"""Transcript scoring with diacritics kept, reciter restarts handled, errors classified.

Reciters sometimes stop and restart a few words back. The reference is the ayah text (one copy), so a
transcript that faithfully writes the repeat is scored as insertions. The old `collapse_restarts` only
caught exact repeats of >= 2 words; a one-vowel difference between the copies, a cut-off first attempt or a
one-word restart stayed as errors, and a repeat the decoder made up (not in the audio) was forgiven too.

Here:
  1. candidates: adjacent hyp spans A B (1..20 words) with B ~ A (char edit distance <= 20% of the longer;
     one-word spans: same letters ignoring diacritics, or A a cut-off prefix of B), whose removal brings the
     hyp closer to the reference (so a real repeat in the ayah, e.g. «دَكًّا دَكًّا», is never removed).
     The first copy is dropped (the reciter's completed attempt is the second). `collapse`.
  2. confirmation: a candidate counts as a restart only if an independent transcript of the same audio
     (FastConformer greedy CTC, full context; or Muaalem's tarteel_transcript) also contains the doubled
     span, compared on bare letters with spaces removed. Unconfirmed candidates stay errors and are listed
     (likely decoder-made repeats).
  3. every remaining error chunk is classified: spacing only («فِي مَا» vs «فِيمَا»), tashkeel only (same
     letters), or letter (anything else, incl. missing/extra words); letter confusions are counted on
     bare letters.

Text is NFC-normalized first (diacritic order, e.g. fatha+shadda vs shadda+fatha, never counts).
"""
import re
import unicodedata
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

import jiwer
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

_DIACRITICS = re.compile("[ً-ْٰـۡ]")  # harakat, tanween, shadda, sukun, dagger alef, tatweel
MAX_SPAN = 20
SPAN_REL_DIST = 0.2
CONFIRM_SCORE = 80


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def skeleton(text: str) -> str:
    return _DIACRITICS.sub("", norm(text))


def _similar_spans(a: List[str], b: List[str]) -> bool:
    sa, sb = " ".join(a), " ".join(b)
    if len(a) == 1:
        ka, kb = skeleton(sa), skeleton(sb)
        return ka == kb or (len(ka) >= 2 and kb.startswith(ka))
    return Levenshtein.distance(sa, sb) <= SPAN_REL_DIST * max(len(sa), len(sb))


def collapse(hyp: str, ref: str, confirm: Optional[Callable[[dict], bool]] = None):
    """Greedy left-to-right restart removal. confirm(candidate) -> bool gates each one (None = accept all).
    Returns (collapsed text, accepted candidates: dropped/kept span text, word index, length)."""
    h, ref = norm(hyp).split(), norm(ref)
    cur = Levenshtein.distance(" ".join(h), ref)
    out, i = [], 0
    while i < len(h):
        for k in range(min(MAX_SPAN, (len(h) - i) // 2), 0, -1):
            a, b = h[i:i + k], h[i + k:i + 2 * k]
            if not _similar_spans(a, b):
                continue
            new = h[:i] + h[i + k:]
            d = Levenshtein.distance(" ".join(new), ref)
            cand = {"index": i, "words": k, "dropped": " ".join(a), "kept": " ".join(b)}
            if d < cur and (confirm is None or confirm(cand)):
                out.append(cand)
                h, cur = new, d
                break
        else:
            i += 1
    return " ".join(h), out


def confirmed_by(cand: dict, audio_text: str) -> bool:
    """True if the independent transcript also has the doubled span (bare letters, no spaces)."""
    doubled = skeleton(cand["dropped"] + cand["kept"]).replace(" ", "")
    hay = skeleton(audio_text).replace(" ", "")
    return bool(hay) and fuzz.partial_ratio(doubled, hay) >= CONFIRM_SCORE


def _chunks(ref_w: List[str], hyp_w: List[str]):
    """Non-equal alignment chunks, adjacent ones merged: (ref words, hyp words, word errors)."""
    if not ref_w:
        return [([], hyp_w, len(hyp_w))] if hyp_w else []
    al = jiwer.process_words(" ".join(ref_w), " ".join(hyp_w) if hyp_w else "").alignments[0]
    out, cur = [], None
    for c in al:
        if c.type == "equal":
            if cur:
                out.append(cur)
            cur = None
            continue
        r, h = ref_w[c.ref_start_idx:c.ref_end_idx], hyp_w[c.hyp_start_idx:c.hyp_end_idx]
        n = max(len(r), len(h)) if c.type == "substitute" else len(r) + len(h)
        cur = (cur[0] + r, cur[1] + h, cur[2] + n) if cur else (r, h, n)
    if cur:
        out.append(cur)
    return out


def classify(ref: str, hyp: str):
    """Word errors per class and bare-letter confusion pairs (ref letter, hyp letter; '' = missing/extra)."""
    classes, conf = Counter(), Counter()
    for r, h, n in _chunks(norm(ref).split(), norm(hyp).split()):
        rs, hs = " ".join(r), " ".join(h)
        if rs.replace(" ", "") == hs.replace(" ", ""):
            classes["spacing"] += n
        elif skeleton(rs).replace(" ", "") == skeleton(hs).replace(" ", ""):
            classes["tashkeel"] += n
        else:
            classes["letter"] += n
            kr, kh = skeleton(rs).replace(" ", ""), skeleton(hs).replace(" ", "")
            for op in Levenshtein.editops(kr, kh):
                a = kr[op.src_pos] if op.tag != "insert" else ""
                b = kh[op.dest_pos] if op.tag != "delete" else ""
                conf[(a, b)] += 1
    return classes, conf


def score(refs: Sequence[str], hyps: Sequence[str], audio_texts: Optional[Sequence[Optional[str]]] = None,
          top_confusions: int = 25) -> Dict:
    """Corpus scores. audio_texts[i]: independent transcript of clip i (None = can't confirm, candidates
    stay errors). Without audio_texts only the raw and unconfirmed (upper-bound) scores are given."""
    refs = [norm(r) for r in refs]
    hyps = [norm(h) for h in hyps]
    any_ = [collapse(h, r) for r, h in zip(refs, hyps)]
    out = {"clips": len(refs), "ref_words": sum(len(r.split()) for r in refs),
           "raw": _wer_cer(refs, hyps),
           "restart_any": {**_wer_cer(refs, [x[0] for x in any_]), "clips": sum(bool(x[1]) for x in any_)}}
    final = hyps
    per_clip = [{"candidates": x[1]} for x in any_]
    if audio_texts is not None:
        conf_ = [collapse(h, r, lambda c, at=at: confirmed_by(c, at)) if at else (h, [])
                 for r, h, at in zip(refs, hyps, audio_texts)]
        final = [x[0] for x in conf_]
        for pc, x in zip(per_clip, conf_):
            pc["confirmed"] = x[1]
        n_any, n_conf = sum(len(x[1]) for x in any_), sum(len(x[1]) for x in conf_)
        out["restart_confirmed"] = {**_wer_cer(refs, final), "restarts": n_conf,
                                    "unconfirmed_repeats": max(0, n_any - n_conf)}
    classes, conf = Counter(), Counter()
    for r, h, pc in zip(refs, final, per_clip):
        c, f = classify(r, h)
        classes += c
        conf += f
        pc["hyp_scored"] = h
        pc["errors"] = dict(c)
    out["word_errors"] = dict(classes)
    out["letter_confusions"] = [{"ref": a, "hyp": b, "n": n} for (a, b), n in conf.most_common(top_confusions)]
    out["per_clip"] = per_clip
    return out


def _wer_cer(refs, hyps):
    hyps = [h if h else "" for h in hyps]
    return {"wer": round(jiwer.wer(list(refs), list(hyps)), 4), "cer": round(jiwer.cer(list(refs), list(hyps)), 4)}
