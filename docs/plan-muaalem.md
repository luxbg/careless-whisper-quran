# Plan: continue training the streaming model on Muaalem

Goal: fewer letter errors (user target: about 1 wrong word per mushaf page, i.e. under 1% WER with diacritics).
Train on `obadx/muaalem-annotated-v3` only (TLOG explicitly out of scope for now).

## Where things stand (2026-10-25)

- Repo: `~/Work/careless-whisper-quran` (fork of WhisperRT/CarelessWhisper, CC BY-NC). Read `STATUS.md`,
  `quran/README.md`, `vast/README.md` first. Commits are local only, nothing pushed.
- Model: Whisper large-v3-turbo Quran fine-tune (`naazimsnh02/whisper-large-v3-turbo-ar-quran`) + block-causal
  encoder + LoRA r16 on q/k/v/out of all encoder and decoder attention (6.55 M params).
- Best checkpoint: **step 24,900** (`mac_test/step24900.ckpt` locally; HF `Luxbg/quran-turbo-streaming-lora`,
  `checkpoints/step-24900/lora.ckpt`). Val corrected CER 0.60% / WER 4.35%; streaming test (EveryAyah, 300 clips,
  restart-tolerant) CER 1.25% @300 ms, 0.70% @600 ms; lag median 0.14 s.
- HF model repo has the model card, 5 reports (`reports/`), all checkpoints, results, logs, whisper.cpp models
  (`ggml/`, f16 + q5_1) and the runtime patch (`runtime/`). Card sources: `hf/` in the repo.
- Prepared EveryAyah data: private HF dataset `Luxbg/quran-everyayah-aligned` (40 GB tars + manifests).
- Mac runtime: patched whisper.cpp in `whisper.cpp/` (optimized build `whisper.cpp/build-opt`, use `QS_LIB_DIR`),
  engine `quran/stream_cpp.py`, live page `quran/live_mic.py`. q5_1: ~41 ms per 300 ms chunk on M3 Pro.
- Vast.ai: box destroyed; credit $6.14 → **needs a top-up before renting** (user's step). Scripts in `vast/`
  (rent.py, push.sh, setup.sh, prep.sh, train.sh, eval.sh, hf_sync.sh, full.sh, after_full.sh); SSH key
  `~/.ssh/vastai_quran`; RTX 4090 at ~$0.63/h worked well (Québec). HF login on the Mac works (user Luxbg); the box
  needs `hf auth login` by the user.

## Known weaknesses to target (from the evaluation)

- Letter confusions on clear audio: ك/ق, ل/ن, ث/ت, ذ/ز, ط/ض, ر/ع; tashkeel slips; word-boundary shifts
  («كَالَّتِي نَقَضَتْ» → «كَالَّتِينَ قَضَتْ»).
- Bismillah alone produces an **empty** transcript (EveryAyah has no bismillah/isti'adha).
- Long ayat: targets truncated at 448 tokens lost EOT → model ends text early (5/1,800 val clips at 24.9k).
- Learning rate never decayed (plateau scheduler stepped per epoch, patience 2) → noisy checkpoints.
- Test set = same professional reciters as train; real-user accuracy unknown.

## Muaalem facts (probed)

- 29 configs: `moshaf_<id>` (27 mushafs, 22 reciters) + `moshaf_metadata`, `reciters_metadata`. 286,586 segments,
  ~99 GB, 16 kHz, MIT license, not gated. Segments are cut at pauses (median 6.3 s, p90 14 s, max ~31 s).
- Fields: `audio`, `segment_index`, `imlaey`, `uthmani`, `tarteel_transcript`, `start_span`/`end_span`
  ({sura_idx, aya_idx, imlaey word idx, uthmani word idx}), `match_ratio` (all >= 0.9, median 1.0), `phonemes`,
  `sifat`, `has_quran`, `has_istiaatha`, `has_bismillah`, `has_sadaka`, reciter + moshaf ids, recitation style
  (murattal / above_murattal / mujawad).
- Probe (40 segments of moshaf_0.0, our model, 300 ms): 37/40 within 2% letter CER of the `imlaey` label; misses
  were model errors (above) + empty output on a bismillah segment. Labels look clean.
- Reciters overlapping EveryAyah: Husary, Minshawi, Abdul Basit, Al-Banna, Mustafa Ismail, Ayyub, Alafasy,
  Al-Tunaiji, Yasser Salamah, Neana, Al-Suesy. New: Ahmed Amer, Ayman Swaid, Ma'srawi, Hudhaify, Abdel-Hakam,
  Soufi, Akhdar, Shaheen, Saber Abd El-Hakam, Al-Rozayky, Ahmed Mohammed Slamah.

## Plan

1. **Text mapping.** The model writes Tanzil "simple" with tashkeel (EveryAyah's spelling); Muaalem's `imlaey` uses
   other conventions (dagger alef «الرَّحْمَٰنِ», «عَلَىٰ», «أَفَمَن» without sukun, idgham shaddas). Get Tanzil
   `quran-simple.txt` keyed by surah|ayah (tanzil.net; check its word split matches EveryAyah's text and Muaalem's
   imlaey word indices), and build each segment's target from its `start_span`/`end_span` word range, across ayah
   boundaries. Decide labels for isti'adha / bismillah / sadaka parts (see questions). Report mismatch counts.
2. **Word timings.** Reuse `quran/align.py` (FastConformer CTC forced alignment, ONNX in HF `extras/`) with the
   assimilated text (`quran/assets/quran-simple-assimilated.txt`) for the same word range; same last-word energy
   fix; skip low-score alignments. Extend `quran/prepare_data.py` with a Muaalem source (parquet per moshaf),
   output the same FLAC + `.wrd` + TSV format.
3. **Splits.** Hold out at least one whole reciter not in EveryAyah (unseen voice) plus a small random slice of
   segments from seen reciters; never train on them. Also keep evaluating on the EveryAyah test sample (300 clips,
   seed 0) to catch regressions.
4. **Pilot first** (cheap): prep + align ~1 moshaf, train ~2-3k steps from step 24,900, check val + streaming on the
   held-out reciter and EveryAyah. Benchmark throughput (`--benchmark`).
5. **Full run** from step 24,900 on all Muaalem train segments, **with a decaying LR** (warmup ~500 steps, cosine
   or linear to ~0; fix `configure_optimizers` / scheduler interval), segments ≤ 30 s (no 448-token truncation
   issue expected; verify). Keep step checkpoints + HF sync as before. Rough cost: ~270k segments ≈ 22.5k steps at
   bs12 ≈ 24 h on a 4090 ≈ $15 + prep.
6. **Evaluate** with `quran.eval_streaming` (rollback 8, cap 8, 300/600 ms, restart-tolerant), the corrected
   validation (`train.py --validate_ckpt`, `VAL_DUMP`), per-letter confusion counts before/after, bismillah test.
7. **Ship**: export + convert to ggml (`quran.export`, convert-pt-to-ggml, whisper-quantize q5_1), check
   `quran.stream_cpp --tsv` speed/CER, update HF card + reports with results.

## Decisions (2026-10-25, user)

- Start from step 24,900 LoRA (keep rank 16).
- Muaalem only; watch EveryAyah 300-clip test, add ~10% EA replay only if EA CER regresses > 0.2 pt.
- Hold out reciters Ahmed Mohamed Amer (id 5, EG) + Ibrahim Al-Akhdar (id 13, SA), ~62 h; plus ~1% random
  segments of seen reciters as val.
- Train on all styles (murattal, above_murattal, mujawad, hadr); report CER per style.
- Label isti'adha + bismillah with fixed Tanzil-simple text; drop segments with sadaka.

## Unresolved questions

- GPU + budget (comparison table given; user to pick, needs Vast top-up).

## Baseline results (2026-10-26, RTX 4090, ~$1.05; results/muaalem-baseline/ on HF, runs-box/results/ locally)

WER with diacritics, restart-confirmed. Unseen = Amer + Al-Akhdar (577 segments), seen = 25 mushafs (1,285).

| Set | Base offline | 24.9k offline (whole clip) | 24.9k 600 ms | 24.9k 300 ms |
|---|---|---|---|---|
| Unseen | 0.47% | 3.43% | 2.42% | 3.31% |
| Seen Muaalem | 0.82% | 4.62% | 3.15% | (stopped, CER ~0.87%) |
| EveryAyah test | 0.81% | – | 3.32% | 4.62% |

- Base model already ~0.6-1 wrong word/page; the gap is the causal model itself (whole-clip decode is no better).
- Errors are mostly letters (114/141 at 300 ms unseen): alef ±, ى→ا, ن→ل/م, ك→ق, ذ→د. 24.9k is weak on mujawad/hadr (6-7% @600 ms vs 2.8% murattal).

## New direction (user, 2026-10-26): option A

Retrain from the base model (not 24.9k): LoRA rank 64 on attention + MLP, distillation from the base model's
whole-clip token distributions + label CE, EveryAyah + Muaalem (unseen reciters held out), cosine schedule,
up to 3 epochs with early stop on unseen 300 ms WER, RTX 5090 (24+ CPU cores). Pilot (~3k steps) first.
Phone cost unchanged (LoRA merged at export). Option B (full fine-tune, 48-80 GB GPU) if A stalls above ~1.5%.

## Unresolved questions (option A)

- Budget ceiling for the full run (~$50 on a 5090 for 3 epochs)?
- Keep 300 ms chunks only, or also train/evaluate 600 ms?
