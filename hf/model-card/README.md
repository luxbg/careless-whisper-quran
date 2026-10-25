---
language:
- ar
license: cc-by-nc-4.0
base_model: naazimsnh02/whisper-large-v3-turbo-ar-quran
datasets:
- tarteel-ai/everyayah
pipeline_tag: automatic-speech-recognition
library_name: pytorch
tags:
- whisper
- streaming
- causal
- quran
- arabic
- tajweed
- lora
- whisper.cpp
model-index:
- name: quran-turbo-streaming-lora (step 24,900)
  results:
  - task:
      type: automatic-speech-recognition
      name: Streaming ASR, 300 ms chunks
    dataset:
      type: tarteel-ai/everyayah
      name: EveryAyah test split (300-clip sample)
      split: test
    metrics:
    - type: cer
      value: 1.25
      name: CER, restart-tolerant (%)
    - type: wer
      value: 4.94
      name: WER, restart-tolerant (%)
  - task:
      type: automatic-speech-recognition
      name: Streaming ASR, 600 ms chunks
    dataset:
      type: tarteel-ai/everyayah
      name: EveryAyah test split (300-clip sample)
      split: test
    metrics:
    - type: cer
      value: 0.70
      name: CER, restart-tolerant (%)
    - type: wer
      value: 3.35
      name: WER, restart-tolerant (%)
---

# Quran Whisper Turbo, causal streaming

A streaming version of [`naazimsnh02/whisper-large-v3-turbo-ar-quran`](https://huggingface.co/naazimsnh02/whisper-large-v3-turbo-ar-quran):
the same Whisper large-v3-turbo fine-tune for Quranic recitation, with a block-causal encoder and a rank-16 LoRA
that teach it to transcribe audio as it arrives, in 300 ms chunks, instead of after a whole 30-second window.
Diacritics (tashkeel) are kept in the output.

The method is WhisperRT (Krichli, Raj and Keshet, [arXiv:2508.12301](https://arxiv.org/abs/2508.12301); the code
repository still uses the paper's first title, *CarelessWhisper*). This repository holds the trained adapters,
whisper.cpp builds for on-device use, the full evaluation record, and reports on how the model was made.

| | Step 24,900 (recommended) |
|---|---|
| Streaming CER / WER, 300 ms chunks | **1.25% / 4.94%** (restart-tolerant), 2.41% / 6.11% raw |
| Streaming CER / WER, 600 ms chunks | **0.70% / 3.35%** (restart-tolerant), 2.10% / 4.75% raw |
| Commit lag after a word ends, 300 ms chunks | median **0.14 s**, 90th percentile 0.34 s |
| Validation CER / WER (1,800 clips) | **0.60% / 4.35%** |
| On-device cost per 300 ms chunk, Apple M3 Pro | **41 ms** mean (whisper.cpp, Metal, 5-bit) |
| Trainable parameters | 6.55 M LoRA weights on a frozen 809 M model (0.8%) |

Test numbers come from 300 clips sampled with a fixed seed from the EveryAyah test split. "Restart-tolerant" and
the other metrics are defined under [Evaluation](#evaluation).

## Contents

- [Model details](#model-details)
- [Results](#results)
- [How to use](#how-to-use)
- [Training data](#training-data)
- [Training procedure](#training-procedure)
- [Evaluation](#evaluation)
- [How it was built](#how-it-was-built)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Citation, license, acknowledgements](#citation-license-acknowledgements)

Detailed reports: [data and alignment](reports/01-data-and-alignment.md) ·
[training](reports/02-training.md) · [streaming decoding and evaluation](reports/03-streaming-evaluation.md) ·
[validation analysis](reports/04-validation-analysis.md) · [on-device runtime](reports/05-on-device-runtime.md)

## Model details

**Base model.** `naazimsnh02/whisper-large-v3-turbo-ar-quran`, a full fine-tune of OpenAI Whisper large-v3-turbo on
EveryAyah: 32 encoder layers, 4 decoder layers, width 1,280, 128 mel bins, 51,866-token vocabulary, 100 languages.
Its weights were converted to the OpenAI checkpoint format and kept frozen.

**What changes.** Whisper's encoder lets every audio frame attend to every other frame in the 30 s window, so it
cannot produce anything final until the window is complete. WhisperRT makes the encoder block-causal: frames are
grouped into blocks (15 encoder frames = 300 ms here) and a block attends only to itself and to earlier blocks; the
first two blocks see each other so the model has some context at the start. Under that mask, a frame's encoding
never changes once it has been computed, so a stream can keep every past frame in a cache and encode only the new
chunk. LoRA adapters teach the model to work from these partial encodings.

**Adapters.** Rank 16 (alpha 16) on the query, key, value and output projections of every encoder self-attention
layer (32 × 4 = 128 projections, 5.24 M parameters) and every decoder self- and cross-attention layer
(4 × 2 × 4 = 32 projections, 1.31 M parameters). Total 6,553,600 trainable parameters. For inference the adapters
can be folded into the base weights, which gives an ordinary Whisper-shaped model; it still needs the block-causal
mask and an encoder cache to stream.

**Decoding.** Greedy, chunk by chunk. After each chunk the decoder re-checks the last 8 tokens it emitted against the
previous chunk's predictions and rolls back from the first one that lost confidence, then appends at most 8 new
tokens. Words the decoder stops revising are treated as committed. See
[report 03](reports/03-streaming-evaluation.md) for how those two settings were chosen.

**Checkpoints.** All are LoRA-only Lightning checkpoints (79 MB each, adapters plus optimizer state). The
recommended one is step 24,900; the others are kept for comparison.

| Checkpoint | Step | Notes |
|---|---|---|
| `checkpoints/step-24900/` | 24,900 | Best validation CER, WER and loss; best 600 ms streaming result. Recommended. |
| `checkpoints/step-26010-final/` | 26,010 | End of epoch 2. Best 300 ms streaming CER by a small margin, but ends long ayat early more often (see report 04). |
| `checkpoints/step-22800/` | 22,800 | Lowest lag at 300 ms. |
| `checkpoints/step-21300/`, `step-17400/` | | Intermediate snapshots. |
| `checkpoints/step-16257/`, `step-09753/` | | Kept automatically by the training run (top two in-training validation WER at the time). |
| `checkpoints/step-13004-epoch1/` | 13,004 | End of epoch 1. |
| `checkpoints/pilot/` | 1,868 | Pilot run on one seventh of the data. |

## Results

### Streaming accuracy and lag, by checkpoint

300 test clips (6.5% of the full test split, fixed seed), greedy decoding, rollback 8, at most 8 new tokens per chunk.
CER and WER keep diacritics. "RT" is the restart-tolerant score. Lag is the delay between the end of a word in the
audio and the moment the decoder commits it.

| Checkpoint | 300 ms CER raw / RT | 300 ms WER RT | 300 ms lag median / p90 | 600 ms CER raw / RT | 600 ms WER RT | 600 ms lag median / p90 |
|---|---|---|---|---|---|---|
| Pilot (step 1,868) | 5.76% / n/a | n/a (17.63% raw) | 0.14 / 0.42 s | 4.99% / n/a ¹ | n/a | 0.32 / 0.64 s ¹ |
| Epoch 1 (13,004) | 2.61% / n/a ² | n/a (7.87% raw) | 0.16 / 0.38 s | 1.95% / n/a ² | n/a (5.89% raw) | 0.32 / 0.64 s |
| 17,400 | 2.02% / 1.16% | 5.82% | 0.16 / 0.36 s | 1.71% / 1.00% | 4.36% | 0.32 / 0.64 s |
| 22,800 | 2.25% / 1.32% | 5.01% | **0.14 / 0.32 s** | 1.87% / 0.87% | 3.77% | 0.28 / 0.60 s |
| **24,900** | 2.41% / 1.25% | 4.94% | 0.14 / 0.34 s | 2.10% / **0.70%** | **3.35%** | 0.32 / 0.60 s |
| Final (26,010) | 2.18% / **1.14%** | **4.68%** | 0.16 / 0.38 s | 1.76% / 0.91% | 3.84% | 0.32 / 0.64 s |
| Causal mask, no adapters | 775% ³ | | | | | |

¹ 100-clip sample. ² Per-clip transcripts were not saved for this run, so the restart-tolerant score could not be
computed. ³ 50 clips: without training the masked model produces runaway text, which is why CER exceeds 100%.

At step 24,900, 209 of the 300 clips are transcribed with no error at all at 300 ms, and 226 at 600 ms. Of the
3,075 words in the sample, 132 (300 ms) and 94 (600 ms) were never committed before the clip ended. For reference,
the live engine this model is meant to replace commits words about 0.47 s after they end.

### Validation trend

Same 1,800 validation clips, same batching and the same block-causal mask (300 ms blocks) for every checkpoint,
teacher-forced. The CER here scores the prediction at every reference position (see [report 04](reports/04-validation-analysis.md)
for why).

![Validation CER and WER by checkpoint](reports/figures/validation_trend.png)

| Checkpoint | CER | WER | Loss | Perfect clips | Ends text early |
|---|---|---|---|---|---|
| Epoch 1 (13,004) | 0.78% | 5.54% | 0.0270 | 1,197 | 2 |
| 17,400 | 0.70% | 5.15% | 0.0230 | 1,248 | 4 |
| 21,300 | 0.66% | 4.95% | 0.0231 | 1,260 | 9 |
| 22,800 | 0.64% | 4.66% | 0.0212 | 1,276 | 5 |
| **24,900** | **0.60%** | **4.35%** | **0.0208** | **1,301** | 5 |
| Final (26,010) | 0.66% | 4.82% | 0.0219 | 1,266 | 19 |

### Training curve

![Training and validation loss](reports/figures/training_loss.png)

### On-device cost

Compute per 300 ms chunk on an Apple M3 Pro (18 GB), 20 test clips. Real time is 300 ms; below that line the model
keeps up with live recitation.

![On-device streaming cost](reports/figures/mac_runtime.png)

| Runtime | Mean / median / p90 per chunk | CER on the 20 clips |
|---|---|---|
| PyTorch on Metal, reference decoding loop | 237 / 204 / 358 ms | ⁴ |
| whisper.cpp, re-encoding the segment each chunk | 250 / 196 / 522 ms | 1.57% |
| whisper.cpp with encoder and cross-attention cache, f16 | 50 / 45 / 75 ms | 1.57% |
| same, 8-bit (q8_0) | 43 / 38 / 65 ms | 1.57% |
| same, 5-bit (q5_1) | **41 / 38 / 60 ms** | 1.48% |

⁴ Measured with an earlier checkpoint (step 15,000); compute cost does not depend on the checkpoint.

The cached runtime produces exactly the same transcripts as re-encoding everything, so the speed-up costs no accuracy.
[Report 05](reports/05-on-device-runtime.md) covers the runtime in detail.

## How to use

The model streams only with the block-causal mask and an encoder cache, so plain Whisper tooling will not stream it.
Two ways to run it are provided, both from the companion code repository (`careless-whisper-quran`, a fork of the
WhisperRT code).

**PyTorch (reference).**

```bash
python -m quran.eval_streaming --base extras/quran-turbo.pt --lora checkpoints/step-24900/lora.ckpt \
  --tsv test.tsv --chunk-ms 300 --look-back 8 --max-tokens 8
```

`quran.streaming_io.load_trained(base, lora)` returns the model; `fold_lora(model)` folds the adapters in for faster
inference.

**whisper.cpp on Apple silicon (recommended for live use).** Apply `runtime/whisper.cpp-streaming.patch` to
whisper.cpp at commit `0c7be69`, build with Metal, and load one of the `ggml/` models through
`quran/stream_cpp.py`. `quran/live_mic.py` turns it into a live captioning page:

```bash
python -m quran.live_mic --ggml ggml/ggml-quran-stream-24900-q5_1.bin   # then open http://localhost:8765
```

Build steps are in [`runtime/README.md`](runtime/README.md).

## Training data

[EveryAyah](https://huggingface.co/datasets/tarteel-ai/everyayah) (`tarteel-ai/everyayah`): professional reciters,
one clip per ayah, 16 kHz mono, with Tanzil "simple" text including diacritics. The original train, validation and
test splits were kept.

| Split | Clips used | Hours | Selection |
|---|---|---|---|
| Train | 156,075 | 561 | every clip up to 30 s that aligned (167,908 candidates, 11,833 skipped) |
| Validation | 1,932 | 7 | every 10th clip, then the same filters |
| Test | 1,963 | 7 | every 10th clip, then the same filters |

Streaming training needs to know when each word was spoken, which EveryAyah does not provide. Word timings were
produced by CTC forced alignment with a FastConformer model trained on Quranic recitation, after matching each clip to
the assimilated spelling that model expects. The prepared data (audio, timings, manifests) is in the private dataset
repository [`Luxbg/quran-everyayah-aligned`](https://huggingface.co/datasets/Luxbg/quran-everyayah-aligned).
Details in [report 01](reports/01-data-and-alignment.md).

## Training procedure

| Setting | Value |
|---|---|
| Objective | Whisper cross-entropy on transcript prefixes, each prefix paired with the audio heard up to that point |
| Streaming simulation | 30 cut points per clip; chunk sizes drawn from 0.1 to 1.0 s, 95% of draws between 0.1 and 0.5 s; first chunk 0.6 s |
| Encoder mask | block-causal, 15-frame (300 ms) blocks, first 2 blocks mutually visible |
| LoRA | rank 16, alpha 16, q/k/v/out of all encoder and decoder attention |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01 (none on biases and layer norms), epsilon 1e-6 |
| Learning-rate schedule | constant in practice (see limitations) |
| Batch size | 12 clips |
| Epochs / steps | 2 / 26,010 |
| Precision | bf16 mixed, gradient checkpointing |
| Hardware | 1 × NVIDIA RTX 4090 24 GB (Vast.ai, Québec), 12.8 GB peak memory |
| Throughput | 3.75 s per step, 3.2 clips per second |
| Wall time | 27 h 50 min (pilot: 2 h 6 min on 22,425 clips) |
| Compute cost | about $22 of rented GPU time for the pilot, the full run and all evaluation |

One change to the reference recipe made this affordable: the original re-encodes the audio for each of the 30 prefixes
in a batch. Under a causal mask one encoder pass yields the same features for every prefix, so the encoder runs once
per batch and each prefix's loss is back-propagated immediately into a shared gradient for the encoder. That cut the
encoder cost by roughly 30 times and brought memory at batch 4 from out-of-memory to 6.1 GB. Details in
[report 02](reports/02-training.md).

## Evaluation

**Streaming evaluation** feeds each test clip chunk by chunk (300 or 600 ms) exactly as a live microphone would and
records the transcript after every chunk.

- CER / WER (raw): edit distance of the final transcript against the ayah text, diacritics kept, whitespace
  normalized only.
- Restart-tolerant CER / WER: reciters sometimes stop and restart a few words back. The audio then contains a
  phrase twice while the reference (the written ayah) contains it once, so a correct transcript is scored as wrong.
  Listening confirmed this on the clips concerned. The restart-tolerant score removes one copy of an immediately
  repeated span of two or more words when the reference does not repeat it at that point. Single repeated words are
  never touched, so legitimate repetitions in the text (such as «دَكًّا دَكًّا») are unaffected. It would also hide a
  phrase that the decoder itself duplicates, so both scores are always reported.
- Commit lag: for each reference word, the time from the end of that word in the audio (from forced alignment) to
  the first chunk after which the word appears and stays in the transcript. Words are matched by edit-distance
  alignment, so one inserted word does not shift every later word. "First lag" (first appearance, even if later
  revised) is in the result files.
- Never committed: words that never reached a stable state before the clip ended.

**Validation** is the training-time check: teacher-forced, with the block-causal mask at 300 ms blocks, the most
likely token at each position. It measures how well the model has learned and reads optimistic next to streaming. [Report 04](reports/04-validation-analysis.md) explains a flaw in its CER and the corrected version
used above.

All result files, with per-clip transcripts, are under `results/`.

## How it was built

The work ran from a feasibility study to an on-device runtime in about two days. In order:

1. Feasibility and design. Decided to start from the existing Quran fine-tune rather than base Whisper, to use
   random chunk sizes, to get word timings from a Quran-specific CTC model, to rent cloud GPUs, and to run a pilot
   before the full run.
2. Port and data pipeline. Converted the Hugging Face weights to the OpenAI format the WhisperRT code expects.
   Fixed a tokenizer mismatch: turbo has 100 languages, the code assumed 99, which shifted every special token by one.
   Built the forced-alignment pipeline, including matching EveryAyah's "simple" spelling to the aligner's assimilated
   spelling (99.95% of clips), reordering vowel-plus-shadda pairs the aligner's tokenizer splits, and taking the last
   word's end from audio energy because the aligner always places the final token on the last frame.
3. Training adaptation. Single encoder pass per batch, per-prefix backward pass to fit memory, gradient
   checkpointing, adapter-only checkpoints, resumable runs and step checkpoints every 300 steps.
4. Infrastructure. Three rentals failed on the host side (outbid, SSH never opened, GPU device injection error)
   before a reliable RTX 4090. ONNX Runtime had to be pinned to its last CUDA 12 build for the aligner.
5. Pilot. One epoch on 22,425 clips. Validation CER fell from 4.3% to 2.15%, but streaming CER was 9.3%.
6. Decoding fixes. Three causes of the gap: the decoder repeated phrases because it re-checked only 2 tokens and
   could append 28 per chunk; the evaluation padded 30-second clips past Whisper's window, which reset the decoder's
   context; and the lag metric compared words by position. Rolling back 8 tokens and capping new tokens at 8 per
   chunk took the pilot's 300 ms CER from 9.3% to 5.45% on the 100-clip tuning sample (5.76% on the full
   300-clip sample). A filter that blocks repeated n-grams
   helped less and wrongly blocked a genuine repetition in 4:113, so it was dropped.
7. Full run. Two epochs on all 156,075 clips. A job-chaining bug (the upload loop ran in the foreground and
   blocked training) cost 40 minutes and was fixed.
8. Evaluation fixes during the run. Found the reciter-restart effect by listening and added restart-tolerant
   scoring. Traced a puzzling rise in validation CER to a handful of long ayat where the model ends the text early,
   and added a CER that is immune to it. Confirmed by bit-exact comparison that the worst clips are poor recordings
   in the source data, not artefacts of preprocessing.
9. Checkpoint selection. Step 24,900 is best on every validation measure and on 600 ms streaming, within noise of
   the best at 300 ms, and ends long ayat early far less often than the final checkpoint.
10. On-device runtime. PyTorch on the Mac took about 200 ms per 300 ms chunk because its decoder recomputes the
    whole transcript every step. The model was ported to whisper.cpp with a block-causal encoder, an encoder cache,
    a cross-attention cache and a rollback-aware decoder call, then quantized, reaching 41 ms per chunk with no
    accuracy loss.

## Limitations

- Same reciters in train and test. EveryAyah's splits share reciters, so these numbers describe familiar,
  professional voices. Accuracy on new voices, amateurs, children or noisy rooms has not been measured.
- Reference text versus recitation. The references are the written ayat. Restarts, and recitation styles that
  differ from the text, count as errors in the raw score. About 2% of clips contain a restart, and their training
  word timings were aligned to text without the repeat.
- Long ayat end early. The training code truncates transcripts to Whisper's 448-token limit, so the longest ayat
  (about 50 words with full diacritics) lost their end-of-text marker. On some of them the model ends the
  transcript too soon: 5 of 1,800 validation clips at step 24,900, 19 at the final step. During streaming this shows
  up mostly as a pause; at the very end of a recitation it can drop the last words.
- Recording quality. Some reciters' source audio carries almost no energy above 2.7 kHz, consistent with a
  low-bitrate original. Several of the worst clips come from them.
- Learning rate never decayed. The plateau scheduler stepped once per epoch with a patience of 2, so with two
  epochs the rate stayed at 1e-4 throughout. Metrics moved noticeably between nearby checkpoints as a result. A
  warmup-and-decay schedule should do better.
- 30-second segments. Like Whisper, one stream covers at most 30 s; longer recitation has to be split, for
  example at pauses, which the live page does.
- whisper.cpp flash attention must stay off: with it, the decoder's cross-attention reads padded rows beyond
  the current audio length.

## Repository layout

```
README.md                      this card
checkpoints/<name>/lora.ckpt   LoRA checkpoints (see Model details)
ggml/                          whisper.cpp models for step 24,900: f16 and q5_1
runtime/                       whisper.cpp patch, ctypes init shim, build notes
extras/quran-turbo.pt          frozen base model in OpenAI format
extras/fastconformer-quran-onnx/  aligner used to build the word timings
results/streaming/             streaming evaluations, per-clip transcripts
results/decode-grid/           pilot decoding grid
results/validation/            per-clip validation predictions for every checkpoint
reports/                       detailed reports and figures
logs/                          training metrics (CSV), hyperparameters, console logs, job scripts
```

Duplicate and intermediate checkpoints from the training runs (full run steps 25,500 and 25,800, pilot steps 1,500
and 1,800) were removed from the main branch during this reorganization and remain available in the repository's
commit history.

## Citation, license, acknowledgements

The streaming method:

```bibtex
@article{krichli2025whisperrt,
  title   = {WhisperRT -- Turning Whisper into a Causal Streaming Model},
  author  = {Krichli, Tomer and Raj, Bhiksha and Keshet, Joseph},
  journal = {arXiv preprint arXiv:2508.12301},
  year    = {2025}
}
```

Built on `naazimsnh02/whisper-large-v3-turbo-ar-quran` and OpenAI Whisper, trained on Tarteel's EveryAyah dataset,
with word timings from a FastConformer Quran model. The training code derives from
[CarelessWhisper-Streaming](https://github.com/tomer9080/CarelessWhisper-Streaming), licensed CC BY-NC 4.0, so these
weights are released for non-commercial use only under the same license.
