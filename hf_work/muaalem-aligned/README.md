---
language:
- ar
license: mit
task_categories:
- automatic-speech-recognition
tags:
- quran
- arabic
- forced-alignment
- word-timestamps
- streaming
source_datasets:
- obadx/muaalem-annotated-v3
pretty_name: Muaalem with word timings
---

# Muaalem with word timings

Training, validation and test data used for
[`Luxbg/quran-turbo-streaming-lora`](https://huggingface.co/Luxbg/quran-turbo-streaming-lora), a causal streaming
version of a Quran Whisper model. It is [Muaalem](https://huggingface.co/datasets/obadx/muaalem-annotated-v3)
(`obadx/muaalem-annotated-v3`, MIT) restricted to segments of at most 30 seconds, relabeled in EveryAyah's
spelling, with a start and end time for every word, produced by CTC forced alignment. Companion to
[`Luxbg/quran-everyayah-aligned`](https://huggingface.co/datasets/Luxbg/quran-everyayah-aligned), in the same format.

| Split | Clips | Hours | Reciters | Selection |
|---|---|---|---|---|
| Train | 260,636 | 758 | 20 (25 mushafs) | every segment up to 30 s that aligned, minus validation |
| Validation | 2,572 | 7.5 | 20 (25 mushafs) | 1% of the same reciters' segments (hash of mushaf + segment) |
| Test (unseen) | 20,604 | 60 | 2 (mushafs 5.0, 13.0) | reciters Ahmed Mohamed Amer and Ibrahim Al-Akhdar, never trained on |

Styles: murattal, above-murattal, mujawwad and hadr, from Muaalem's per-mushaf metadata (`style` column).

## Contents

```
train/moshaf_<id>.tar        one archive per mushaf (25), audio and word timings
validation.tar, test_unseen.tar
meta/train.tsv, meta/validation.tsv, meta/test_unseen.tsv     manifests
meta/manifests.tar           per-parquet manifests and skip lists from preparation
```

Each clip is a 16 kHz mono FLAC with a `.wrd` file beside it, one line per word: `start end word`, with start and
end in samples. Manifest columns: `wav_path`, `tg_path` (the `.wrd` file), `raw_text` (EveryAyah / Tanzil "simple"
spelling with diacritics), `reciter`, `duration` (seconds), `align_score` (mean log-probability per frame of the
alignment path), `reciter_id`, `moshaf_id`, `style`, `match_ratio` (Muaalem's own text match), `segment`.

Extract the archives at the repository root. The manifests hold absolute paths from the machine that built them
(`/workspace/careless-whisper-quran/prepared-muaalem-full/...`); replace that prefix with the extraction directory.

## How it was made

Labels come from each segment's word span in the Quran (Muaalem's `start_span` / `end_span`), written in
EveryAyah's spelling so both datasets share one target text; isti'adha and bismillah get fixed text and sadaka
segments are dropped. Timings come from a FastConformer CTC model trained on Quranic recitation
(`Muno459/fastconformer-quran`, ONNX; a copy is in the model repository under `extras/`), aligned against the
assimilated spelling it was trained on and mapped back word for word. Segments over 30 s, that fail to align or
align with a low score are skipped; the skip lists are in `meta/manifests.tar`.

Code: `quran/prepare_muaalem.py` in the model's training repository.

## Credit and license

Audio and segment annotations: Muaalem (`obadx/muaalem-annotated-v3`), MIT license. This derived dataset is
released under the same MIT license.
