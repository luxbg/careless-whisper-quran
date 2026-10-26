"""Checks for quran.scoring. Run: python tests/test_scoring.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quran.scoring import classify, collapse, label_confirm, norm, respace, score, timing_confirm  # noqa: E402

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
    assert text == norm(ref)  # the copy with the glued «فِ» is the one dropped


def test_real_repeat_in_ayah_kept():
    ref = "كَلَّا إِذَا دُكَّتِ الْأَرْضُ دَكًّا دَكًّا"
    text, c = collapse(ref, ref)
    assert text == norm(ref) and not c


def _steps(times_words):
    """[(t, n words of HYP_826 committed)] -> streaming steps"""
    w = norm(HYP_826).split()
    return [(t, " ".join(w[:n])) for t, n in times_words]


def test_timing_confirm():
    # HYP_826 = 3-word span twice + 2 words; clip 6 s for 5 ref words -> 1.2 s/word, span ~3.6 s
    real = _steps([(0.3, 1), (1.2, 3), (2.4, 4), (4.5, 6), (6.0, 8)])   # 2nd copy stable 3.3 s after 1st
    fake = _steps([(0.3, 1), (1.2, 3), (1.5, 6), (2.4, 7), (6.0, 8)])   # 2nd copy within one chunk
    assert collapse(HYP_826, REF_826, timing_confirm(real, HYP_826, 6.0, REF_826))[0] == norm(REF_826)
    assert collapse(HYP_826, REF_826, timing_confirm(fake, HYP_826, 6.0, REF_826))[1] == []


def test_quranic_repeats():
    r = "كَلَّا إِذَا دُكَّتِ الْأَرْضُ دَكًّا دَكًّا"
    assert collapse(r + " دَكًّا", r)[0] == norm(r)            # third copy = restart, removed
    assert collapse("كَلَّا إِذَا دُكَّتِ الْأَرْضُ دَكًّا", r)[1] == []  # missing copy stays an error
    for r in ["هَيْهَاتَ هَيْهَاتَ لِمَا تُوعَدُونَ", "وَالسَّابِقُونَ السَّابِقُونَ",
              "فَإِنَّ مَعَ الْعُسْرِ يُسْرًا إِنَّ مَعَ الْعُسْرِ يُسْرًا"]:
        assert collapse(r, r) == (norm(r), [])
    r = "فَإِنَّ مَعَ الْعُسْرِ يُسْرًا إِنَّ مَعَ الْعُسْرِ يُسْرًا"  # reciter restarts the second ayah
    assert collapse(r + " إِنَّ مَعَ الْعُسْرِ يُسْرًا", r)[0] == norm(r)


def test_unconfirmed_repeat_stays_error():
    s = score([REF_826], [HYP_826], [label_confirm(False)])
    assert s["restart_confirmed"]["restarts"] == 0 and s["restart_confirmed"]["unconfirmed_repeats"] == 1
    assert s["restart_confirmed"]["wer"] == s["raw"]["wer"] > 0
    assert score([REF_826], [HYP_826], [None])["restart_confirmed"]["wer"] > 0
    assert score([REF_826], [HYP_826], [label_confirm(True)])["restart_confirmed"]["wer"] == 0


def test_classes():
    c, conf = classify("فَلَا جُنَاحَ عَلَيْكُمْ فِيمَا فَعَلْنَ", "فَلَا جُنَاحَ عَلَيْكُمْ فِي مَا فَعَلْنَ")
    assert c == {"spacing": 2}
    c, _ = classify("أَنْ تَكُونُوا صَالِحِينَ", "أَنْ تَكُونُوا صَالِحُونَ")
    assert c == {"letter": 1}
    c, _ = classify("نُفُوسِكُمْ إِنْ", "نُفُوسُكُمْ إِنْ")
    assert c == {"tashkeel": 1}
    c, conf = classify("كَالَّتِي نَقَضَتْ", "قَالَّتِي نَقَضَتْ")
    assert c == {"letter": 1} and conf == {("ك", "ق"): 1}


def test_spacing_forgiven():
    ref = "فَلَا جُنَاحَ عَلَيْكُمْ فِيمَا فَعَلْنَ"
    assert respace(ref, "فَلَا جُنَاحَ عَلَيْكُمْ فِي مَا فَعَلْنَ") == norm(ref)
    assert respace("لِكَيْلَا تَحْزَنُوا", "لِكَيْ لَا تَحْزَنُوا") == norm("لِكَيْلَا تَحْزَنُوا")
    assert respace("أَمْ شَجَرَةُ الزَّقُّومِ", "أَمْشَجَرَةُ الزَّقُّومِ") == norm("أَمْ شَجَرَةُ الزَّقُّومِ")
    # boundary shifted, same letters and tashkeel: spacing-only too
    assert respace("كَالَّتِي نَقَضَتْ", "كَالَّتِينَ قَضَتْ") == norm("كَالَّتِي نَقَضَتْ")
    bad = "كَالَّتِينَ قَضَتَ"  # plus a tashkeel slip: stays an error
    assert respace("كَالَّتِي نَقَضَتْ", bad) == norm(bad)
    s = score([ref], ["فَلَا جُنَاحَ عَلَيْكُمْ فِي مَا فَعَلْنَ"])
    assert s["raw"]["wer"] > 0 and s["score"]["wer"] == 0


def test_diacritic_order_ignored():
    assert score(["إِن\u064e\u0651"], ["إِن\u0651\u064e"])["raw"]["wer"] == 0  # fatha+shadda vs shadda+fatha


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
