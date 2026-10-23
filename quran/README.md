# Quran fork

CarelessWhisper (causal streaming Whisper, arXiv 2508.12301) adapted to
`naazimsnh02/whisper-large-v3-turbo-ar-quran`. Non-commercial (upstream code is CC BY-NC 4.0).

## Pipeline

1. **Convert** the HF fine-tune to OpenAI `.pt` (what `whisper_rt` and whisper.cpp read):
   ```bash
   python -m quran.convert_hf_to_openai --out models/quran-turbo.pt --dtype float32 --check
   ```
2. **Prepare data**: EveryAyah shards → 16 kHz FLAC + `.wrd` word timings + TSV manifests.
   Word timings come from CTC forced alignment with the offline FastConformer-Quran ONNX
   (gated on HF; copy `model.onnx`, `tokens.txt`, `tokenizer.model` from
   `~/Work/tarteel/onnx-fastconformer-quran`). Clips over 30 s are dropped (as in the original fine-tune).
   ```bash
   python -m quran.prepare_data --split validation --out prepared --fc-model-dir fc --device cuda --workers 8
   python -m quran.prepare_data --split train --every 7 --out prepared --fc-model-dir fc --device cuda --workers 8  # pilot
   ```
3. **Train** (random chunk size 0.1–1.0 s, one encoder pass per batch):
   ```bash
   PREPARED_DIR=prepared python training_code/train.py --lora --streaming_train --simulate_stream \
     --random_masking --shared_encoder --dataset EVERYAYAH-ALIGNED --size models/quran-turbo.pt --lang ar \
     --batch_size 4 --rank 16 --gran 15 --extra_gran_blocks 1 --num_slices 30 --learning_rate 1e-4 \
     --precision bf16-mixed --grad_checkpointing --strategy auto --ckpt auto --ckpt_every_n_steps 300
   ```
   `--ckpt auto` resumes from `runs/ckpts/<run>/steps_checkpoint/last.ckpt`. Checkpoints hold only LoRA weights.

## Changes vs upstream

- Turbo: tokenizer uses the model's `num_languages` (100; upstream's default 99 shifted every special
  token by one), streaming spectrogram uses `dims.n_mels` (128).
- `--lang ar`; non-English validation keeps diacritics (whitespace-only normalization), logs CER too.
- `--shared_encoder`: upstream re-runs the encoder per slice and steps the optimizer per slice
  (~num_slices × encoder cost). Under the block-causal mask one pass gives the same prefix features
  (except the conv frontend's one-mel-frame lookahead at each cut); slice losses are averaged into one step.
- `--grad_checkpointing`, `--precision`, `--grad_clip`, CSV logger by default, step checkpoints
  (last 2 + `last.ckpt`), `--ckpt auto`, LoRA-only checkpoints, `--out_dir` instead of hardcoded paths.
- `pyaudio` optional (mic input only).

## Alignment notes

- EveryAyah text is Tanzil "simple"; FastConformer expects the assimilated spelling. Each clip is
  matched to its ayah by bare letters and aligned with `quran/assets/quran-simple-assimilated.txt`
  (99.95% of ≤30 s clips match, word counts identical; the rest are skipped).
- The model emits every clip's final token on the last frame, even after seconds of silence. The last
  word's end is taken from audio energy (last 80 ms frame above 10% of peak RMS) instead.

## Evaluation, export, checks

- `python -m quran.eval_streaming --base models/quran-turbo.pt --lora <ckpt> --tsv prepared/test.tsv --chunk-ms 300 600`
  streams clips chunk by chunk; reports WER/CER and per-word stable/first commit lag vs aligned word ends.
  Loop validated with upstream's released English RCS model on `tests/jfk.wav` (exact transcript at 300/600 ms).
- `python -m quran.export --base … --lora … --out … [--check]` folds LoRA into plain weights
  (checked: max logit diff 4e-5 vs LoRA model). Streams only with the block-causal mask + encoder KV cache.
- `python -m quran.listen_alignment --tsv prepared/validation.tsv --out prepared/listen.html`: word buttons
  to check alignment by ear.
- `train.py --benchmark N --usd_per_hour X` times N steps and projects run time/cost.
- Vast.ai runbook: `vast/README.md`.
- Don't run turbo fp32 jobs in parallel on an 18 GB Mac (each ~3–6 GB).
