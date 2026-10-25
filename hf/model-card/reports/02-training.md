# Report 02: Training

## Starting point

The base model, `naazimsnh02/whisper-large-v3-turbo-ar-quran`, is a full fine-tune of Whisper large-v3-turbo on
EveryAyah. Starting from it rather than from base Whisper kept the Quran-specific knowledge, so the new adapters
only had to learn streaming. The Hugging Face weights were converted to the OpenAI checkpoint layout used by the
WhisperRT code (587 tensors) and checked by transcribing a clip.

One porting bug had to be fixed first: the training code built its tokenizer for 99 languages, while turbo has 100.
That shifts the IDs of every special token (start of transcript, language, task, end of text) by one, which corrupts
training targets without raising an error.

## How the model learns to stream

For each clip, 30 cut points split the audio into chunks of random length (0.1 to 1.0 s, 95% of draws between 0.1
and 0.5 s, first chunk 0.6 s). For every cut point the model sees the audio up to that point, through the
block-causal encoder, and is trained to produce the words whose aligned end falls before the cut. Training on random
chunk sizes lets one model serve several chunk sizes at inference.

## Making it affordable

The reference implementation runs the encoder once per cut point: 30 encoder passes per batch. Under the block-causal
mask, a frame's encoding does not depend on any later frame, so a single pass over the whole clip yields exactly the
features each prefix would have produced, apart from a one-frame look-ahead of the convolutional front end at each
cut. The training step therefore encodes once, runs the decoder for each prefix, back-propagates each prefix's loss
immediately into a gradient on the detached encoder output, and pushes the accumulated gradient through the encoder
once. This cut encoder work by about 30 times. Back-propagating per prefix also fixed memory: holding vocabulary-sized
logits for 30 prefixes ran a 24 GB GPU out of memory at batch 4; per-prefix backward brought peak memory to 6.1 GB.

Other changes to the training code: gradient checkpointing, bf16 mixed precision, checkpoints that store only the
adapters (79 MB instead of 3 GB), step checkpoints every 300 steps with automatic resume, a CSV logger, a benchmark
mode that projects run time and cost, and CER in the validation step (diacritics kept).

## Configuration

| Setting | Value |
|---|---|
| Adapters | LoRA rank 16, alpha 16, on q, k, v and output projections of all 32 encoder and 4 decoder layers (self- and cross-attention) |
| Trainable parameters | 6,553,600 (encoder 5,242,880, decoder 1,310,720) |
| Encoder mask | 15-frame (300 ms) blocks, first two blocks mutually visible |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, epsilon 1e-6 |
| Scheduler | ReduceLROnPlateau on validation loss, patience 2, stepped once per epoch, so it never fired |
| Batch | 12 clips, one optimizer step per batch |
| Precision | bf16 mixed |
| Validation | 4 times per epoch, 150 batches (1,800 clips) |

## Benchmark and cost

Measured on the RTX 4090 before the pilot: batch 4 ran at 2.0 clips per second with 6.1 GB peak memory; batch 12 at
3.2 clips per second (3.75 s per step) with 12.8 GB. The benchmark projected 2.1 h and $1.32 for the pilot and
about 14.6 h per epoch on the full data. The GPU was rented on Vast.ai at $0.634 per hour; the whole instance,
including the pilot, the full run, every evaluation and the uploads, cost about $22.

## Pilot

One epoch on 22,425 clips (every seventh training clip), 1,868 steps, 2 h 6 min.

| Step | Validation CER | Validation WER | Validation loss |
|---|---|---|---|
| 466 | 4.31% | 23.37% | 0.112 |
| 933 | 2.90% | 18.36% | 0.084 |
| 1,400 | 2.47% | 15.51% | 0.074 |
| 1,867 | 2.15% | 14.27% | 0.065 |

Streaming accuracy lagged far behind (9.3% CER at 300 ms); [report 03](03-streaming-evaluation.md) traces that to
decoding and evaluation problems, not to the model. The pilot was judged a go on lag, with CER expected to fall
with more data.

## Full run

Two epochs on all 156,075 training clips: 26,010 steps, 27 h 50 min, from 21:18 UTC on 23 October 2026 to 01:08
UTC on 25 October.

| Step | In-training validation CER | WER | Loss |
|---|---|---|---|
| 3,250 | 1.78% | 11.50% | 0.0537 |
| 6,501 | 1.26% | 8.36% | 0.0397 |
| 9,752 | 1.09% | 7.27% | 0.0330 |
| 13,003 (end of epoch 1) | 0.82% | 5.67% | 0.0268 |
| 16,256 | 0.98% | 5.29% | 0.0243 |
| 19,507 | 1.13% | 5.92% | 0.0252 |
| 22,758 | 1.70% | 6.19% | 0.0246 |
| 26,009 (end) | 3.19% | 7.20% | 0.0220 |

![Training and validation loss](figures/training_loss.png)

The rising CER in the second epoch looked like overfitting, but loss kept falling. [Report 04](04-validation-analysis.md)
shows the rise came from a handful of long ayat where the model ends the transcript early, and that a corrected CER
falls steadily to step 24,900.

## Infrastructure notes

- Three rentals failed before a reliable machine: an interruptible RTX PRO 6000 bid was outbid, an A100 never opened
  its SSH port, and an RTX 4090 in the UK failed to start with a GPU device-injection error. The Québec RTX 4090 then
  ran for about 34 hours without a fault.
- ONNX Runtime's current GPU build requires CUDA 13 libraries; the aligner was pinned to version 1.23.2, the last
  CUDA 12 build, and the CUDA libraries are loaded through PyTorch before the session is created.
- Freeing the dataset download cache after each shard only removed a symbolic link, leaving 111 GB of data in place.
  The cache was cleared once preparation finished, and the code was fixed to delete the underlying file.
- After data preparation, the job chain started the checkpoint upload loop in the foreground, which blocked training
  for about 40 minutes until it was moved to its own session.
- Checkpoints and logs were synchronized to this repository every 10 minutes throughout.
