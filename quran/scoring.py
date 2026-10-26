"""Transcript scoring with diacritics kept, reciter restarts handled, errors classified.

Reciters sometimes stop and restart a few words back. The reference is the ayah text (one copy), so a
transcript that faithfully writes the repeat is scored as insertions. The old `collapse_restarts` only
caught exact repeats of >= 2 words; a one-vowel difference between the copies, a cut-off first attempt or a
one-word restart stayed as errors, and a repeat the decoder made up (not in the audio) was forgiven too.

Here:
  1. candidates: adjacent hyp spans A B (1..20 words) with B ~ A (char edit distance <= 20% of the longer;
     one-word spans: same letters ignoring diacritics, or A a cut-off prefix of B), whose removal brings the
     hyp closer to the reference (so a real repeat in the ayah, e.g. «دَكًّا دَكًّا», is never removed).
     The copy whose removal leaves the hyp closest to the ref is dropped (the first on a tie). `collapse`.
     Repeats in the ayah text itself («دَكًّا دَكًّا», «هَيْهَاتَ هَيْهَاتَ», 94:5-6) are kept: removing one
     moves the hyp away from the ref. A third copy (a restart on top of them) is removed.
  2. confirmation: a candidate counts as a restart only if confirmed; unconfirmed ones stay errors (listed,
     likely decoder-made repeats). Sources, in order:
       - ear labels (`quran/assets/everyayah-test-restarts.json`, clip-level yes/no);
       - timing (`timing_confirm`): in a real restart the second copy is committed while its audio arrives,
         i.e. the gap between the two copies becoming stable is >= TIMING_MIN_RATIO of the time the span
         takes this reciter. A decoder-made repeat lands within a chunk or two. On the 13 EveryAyah test
         candidates of step 24,900 (all real by ear) the ratio was 0.57-0.98.
     Not usable (checked 2026-10-26): FastConformer greedy transcripts and forced-alignment scores. It was
     trained on ayah text too and drops repeats the ear confirms; clip duration vs reciter rate is too noisy.
  3. spacing-only differences («فِي مَا» vs «فِيمَا», same letters and tashkeel) are forgiven in `score`.
  4. every remaining error chunk is classified: spacing only (counted, already forgiven), tashkeel only (same
     letters), or letter (anything else, incl. missing/extra words); letter confusions are counted on
     bare letters.

Text is NFC-normalized first (diacritic order, e.g. fatha+shadda vs shadda+fatha, never counts).
"""
import re
import unicodedata
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

import jiwer
from rapidfuzz.distance import Levenshtein

_DIACRITICS = re.compile("[ً-ْٰـۡ]")  # harakat, tanween, shadda, sukun, dagger alef, tatweel
MAX_SPAN = 20
SPAN_REL_DIST = 0.2
TIMING_MIN_RATIO = 0.4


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
    Returns (collapsed text, accepted candidates). A candidate has the dropped/kept span text, its length
    and `orig_index`: where the dropped copy starts in the uncollapsed hyp."""
    h, ref = norm(hyp).split(), norm(ref)
    pos = list(range(len(h)))
    cur = Levenshtein.distance(" ".join(h), ref)
    out, i = [], 0
    while i < len(h):
        for k in range(min(MAX_SPAN, (len(h) - i) // 2), 0, -1):
            a, b = h[i:i + k], h[i + k:i + 2 * k]
            if not _similar_spans(a, b):
                continue
            # drop whichever copy leaves the hyp closest to the ref (first on a tie): in 94:5-6 the copies
            # differ by «فَ» and only dropping the second gives the ayah back
            d, j = min((Levenshtein.distance(" ".join(h[:j] + h[j + k:]), ref), j) for j in (i, i + k))
            cand = {"orig_index": pos[i], "words": k, "dropped": " ".join(h[j:j + k]),
                    "kept": " ".join(b if j == i else a)}
            if d < cur and (confirm is None or confirm(cand)):
                out.append(cand)
                h, pos, cur = h[:j] + h[j + k:], pos[:j] + pos[j + k:], d
                break
        else:
            i += 1
    return " ".join(h), out


def timing_confirm(steps: Sequence, hyp: str, duration_s: float, ref: str) -> Callable[[dict], bool]:
    """steps: [(audio time s, hypothesis text)] after each streaming chunk, hyp: the final one."""
    final = norm(hyp).split()
    hist = [(t, norm(x).split()) for t, x in steps]
    per_word = duration_s / max(1, len(norm(ref).split()))

    def stable_at(n):
        ok = [w[:n] == final[:n] for _, w in hist]
        k = len(ok) - 1
        while k > 0 and ok[k - 1]:
            k -= 1
        return hist[k][0]

    def confirm(c):
        i, k = c["orig_index"], c["words"]
        if not hist or i + 2 * k > len(final):
            return False
        return stable_at(i + 2 * k) - stable_at(i + k) >= TIMING_MIN_RATIO * k * per_word
    return confirm


LABELS_PATH = __import__("pathlib").Path(__file__).resolve().parent / "assets" / "everyayah-test-restarts.json"


def load_labels(path=LABELS_PATH) -> Dict[str, bool]:
    """{"reciter/clip.flac": bool}"""
    import json
    return json.loads(path.read_text())["clips"] if path.exists() else {}


def clip_key(wav_path: str) -> str:
    p = str(wav_path).replace("\\", "/").split("/")
    return "/".join(p[-2:])


def label_confirm(real: Optional[bool]) -> Optional[Callable[[dict], bool]]:
    """Clip-level ear label: True = the reciter repeats, False = said once, None = not labeled."""
    return None if real is None else (lambda c: real)


def _chunks(ref_w: List[str], hyp_w: List[str]):
    """Non-equal alignment chunks, adjacent ones merged: (ref words, hyp words, word errors, hyp start, hyp end)."""
    if not ref_w:
        return [([], hyp_w, len(hyp_w), 0, len(hyp_w))] if hyp_w else []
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
        cur = ((cur[0] + r, cur[1] + h, cur[2] + n, cur[3], c.hyp_end_idx) if cur
               else (r, h, n, c.hyp_start_idx, c.hyp_end_idx))
    if cur:
        out.append(cur)
    return out


def respace(ref: str, hyp: str) -> str:
    """Forgive spacing-only differences («فِي مَا» for «فِيمَا»): such hyp chunks take the ref's words."""
    hyp_w = norm(hyp).split()
    out, last = [], 0
    for r, h, _, hs, he in _chunks(norm(ref).split(), hyp_w):
        if h and "".join(r) == "".join(h):
            out += hyp_w[last:hs] + r
            last = he
    return " ".join(out + hyp_w[last:])


def classify(ref: str, hyp: str):
    """Word errors per class and bare-letter confusion pairs (ref letter, hyp letter; '' = missing/extra)."""
    classes, conf = Counter(), Counter()
    for r, h, n, _, _ in _chunks(norm(ref).split(), norm(hyp).split()):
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


def score(refs: Sequence[str], hyps: Sequence[str],
          confirms: Optional[Sequence[Optional[Callable[[dict], bool]]]] = None, top_confusions: int = 25) -> Dict:
    """Corpus scores. confirms[i]: candidate -> bool for clip i (None = can't confirm, candidates stay
    errors). Without confirms only the raw and unconfirmed (upper-bound) restart scores are given, and the
    error classes are counted on the raw hyps."""
    refs = [norm(r) for r in refs]
    hyps = [norm(h) for h in hyps]
    any_ = [collapse(h, r) for r, h in zip(refs, hyps)]
    out = {"clips": len(refs), "ref_words": sum(len(r.split()) for r in refs),
           "raw": _wer_cer(refs, hyps),
           "restart_any": {**_wer_cer(refs, [x[0] for x in any_]), "clips": sum(bool(x[1]) for x in any_)}}
    final = hyps
    per_clip = [{"candidates": x[1]} for x in any_]
    if confirms is not None:
        conf_ = [collapse(h, r, cf) if cf else (h, []) for r, h, cf in zip(refs, hyps, confirms)]
        final = [x[0] for x in conf_]
        for pc, x in zip(per_clip, conf_):
            pc["confirmed"] = x[1]
        n_any, n_conf = sum(len(x[1]) for x in any_), sum(len(x[1]) for x in conf_)
        out["restart_confirmed"] = {**_wer_cer(refs, final), "restarts": n_conf,
                                    "unconfirmed_repeats": max(0, n_any - n_conf)}
    # official score: confirmed restarts removed (when confirms given) and spacing-only differences forgiven
    scored = [respace(r, h) for r, h in zip(refs, final)]
    out["score"] = {**_wer_cer(refs, scored), "spacing_forgiven_clips": sum(a != b for a, b in zip(final, scored))}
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
