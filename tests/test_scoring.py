"""Checks for quran.scoring. Run: python tests/test_scoring.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quran.scoring import classify, collapse, confirmed_by, norm, score  # noqa: E402

# 8:26, step 24,900 @300 ms: copies differ by one vowel (النَّاسَ / النَّاسُ)
REF_826 = "أَنْ يَتَخَطَّفَكُمُ النَّاسُ فَآوَاكُمْ وَأَيَّدَكُمْ"
HYP_826 = "أَنْ يَتَخَطَّفَكُمُ النَّاسَ أَنْ يَتَخَطَّفَكُمُ النَّاسُ فَآوَاكُمْ وَأَيَّدَكُمْ"


def test_fuzzy_restart_collapsed():
    text, c = collapse(HYP_826, REF_826)
    assert text == norm(REF_826) and len(c) == 1 and c[0]["words"] == 3


def test_one_word_restart():
    ref = "خَيْرًا مِنْكُنَّ مُسْلِمَاتٍ مُؤْمِنَاتٍ"
    text, c = collapse("خَيْرًا مِنْكُنَّ مُسْلِمَاتِ مُسْلِمَاتٍ مُؤْمِنَاتٍ", ref)
    assert text == norm(ref) and len(c) == 1


def test_glued_restart():
    ref = "فِي الْأَرْضِ يَتَبَوَّأُ مِنْهَا حَيْثُ يَشَاءُ"
    text, _ = collapse("فِي الْأَرْضِ يَتَبَوَّأُ مِنْهَا فِيَتَبَوَّأُ مِنْهَا حَيْثُ يَشَاءُ", ref)
    assert text == "فِي الْأَرْضِ فِيَتَبَوَّأُ مِنْهَا حَيْثُ يَشَاءُ"  # first copy dropped; the glued «فِ» stays an error


def test_real_repeat_in_ayah_kept():
    ref = "كَلَّا إِذَا دُكَّتِ الْأَرْضُ دَكًّا دَكًّا"
    text, c = collapse(ref, ref)
    assert text == norm(ref) and not c


def test_unconfirmed_repeat_stays_error():
    # the audio transcript has one copy only -> decoder-made repeat, not forgiven
    audio_one_copy = "ان يتخطفكم الناس فاواكم وايدكم"
    audio_two_copies = "ان يتخطفكم الناس ان يتخطفكم الناس فاواكم وايدكم"
    _, cands = collapse(HYP_826, REF_826)
    assert not confirmed_by(cands[0], audio_one_copy)
    assert confirmed_by(cands[0], audio_two_copies)
    s = score([REF_826], [HYP_826], [audio_one_copy])
    assert s["restart_confirmed"]["restarts"] == 0 and s["restart_confirmed"]["unconfirmed_repeats"] == 1
    assert s["restart_confirmed"]["wer"] == s["raw"]["wer"] > 0
    s = score([REF_826], [HYP_826], [audio_two_copies])
    assert s["restart_confirmed"]["wer"] == 0


def test_classes():
    c, conf = classify("فَلَا جُنَاحَ عَلَيْكُمْ فِيمَا فَعَلْنَ", "فَلَا جُنَاحَ عَلَيْكُمْ فِي مَا فَعَلْنَ")
    assert c == {"spacing": 2}
    c, _ = classify("أَنْ تَكُونُوا صَالِحِينَ", "أَنْ تَكُونُوا صَالِحُونَ")
    assert c == {"letter": 1}
    c, _ = classify("نُفُوسِكُمْ إِنْ", "نُفُوسُكُمْ إِنْ")
    assert c == {"tashkeel": 1}
    c, conf = classify("كَالَّتِي نَقَضَتْ", "قَالَّتِي نَقَضَتْ")
    assert c == {"letter": 1} and conf == {("ك", "ق"): 1}


def test_diacritic_order_ignored():
    assert score(["إِن\u064e\u0651"], ["إِن\u0651\u064e"])["raw"]["wer"] == 0  # fatha+shadda vs shadda+fatha


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
