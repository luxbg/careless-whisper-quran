# Tier 0 long-form streaming (2026-10-29)

Unbounded-length live transcription for the causal Quran Whisper without retraining. Code in `tier0/` (not committed
at the time of writing). Read this before touching window handover, the 30 s limit, or the `tier0/` runtime.

## Problem
Encoder positions are a fixed 1500-row sinusoid table added once at the conv output (30 s); K/V cached for a frame
has its absolute position baked in from layer 0 up, so cached frames cannot be shifted (no RoPE re-rotation).
Decoder positions are learned, 448. Training clips were <=30 s, start at position 0, empty text context. A time-based
window reset breaks the word it lands in and doubles/drops words at the join.

Research conclusions (nothing found published for stock Whisper beyond chunk+prompt systems):
- Whisper-Streaming (local agreement), Simul-Whisper/SimulStreaming (truncation detection, `max_context_tokens`),
  whisper.cpp stream (keep audio + prompt tokens) all chain windows with a text prompt. Truly unbounded streamers use
  RoPE/relative positions with fixed left context (cache-aware streaming Conformer, StreamingLLM-style sinks).
- Using a *prefix* of the position table is native (whisper.cpp `audio_ctx`); positions >=1500 are untrained
  (untested here: extend/wrap/interpolate zero-shot is an open experiment).
- Tier 1 (not done): LoRA continuation with random word-boundary crops + `startofprev` prompt + noise/echo augmentation.
  Tier 2 (not done): local causal attention (~10 s) + wrapped positions, trained on concatenated ayahs; no resets at all.

## What Tier 0 does (`tier0/stream.py`, class `Stream`)
1. Window 0 starts at stream start. When its age >= `shadow_start` (15 s) a **shadow** encoder starts at the quietest
   100 ms spot in [now-11 s, now-6 s] and catches up 4 blocks per push (no re-encode spike).
2. **Which word precedes the spot is unknown**, so for each candidate word j (words whose last token appeared near the
   spot, else the last word before it) the shadow is run teacher-forced: prompt = `<|startofprev|>` + last 32 tokens up
   to word j, then the old window's own tokens after j. Score = fraction of positions where the shadow's argmax equals
   those tokens (first token may be in top-8). Accept >= 0.85. Otherwise mark the spot failed, try another (1 s later).
   One decoder pass per candidate.
3. **Cutover**: finalize words <= j into `hist`, adopt shadow encoder + old tokens after j. Hard cap 26 s forces a cut.
4. **Lead-in noise (critical)**: every new window gets 400 ms of Gaussian noise at the RMS of the quiet spot before its
   first sample. Without it the new window clips the first consonant (`لِقَوْمٍ`->`قَقَوْ`, `وَنَذِيرًا`->`بَنَذِ`) and
   only 2/9 handovers validated; with it plus the lenient first-token check 23/23 validated on 3 min.
5. Decoder policy per block: re-check last 8 tokens against newest audio (drop from first token whose argmax changed),
   then greedy-add <=8 tokens. Only those tokens go through the decoder (self-attn KV cache, cross K/V computed once).
6. Display: `transcript()` -> (final, tentative). Final = token unchanged >= 2 blocks (0.6 s) AND not among last 2
   tokens, cut back to a word start. Measured on 3.5 min: only 50 revisions in 54k token-steps, 90% of revised tokens
   were < 2 blocks old and almost all within the last few tokens. Old rule (age>=4 blocks) held back 6.3 tokens; new
   rule 2.6 tokens with ~1 changed final token per 3 min. `settle_blocks=3` gives 0 changes at 4.4 tokens.

Backends (`--backend cpp|torch`, cpp default):
- `cpp`: whisper.cpp patched runtime via ctypes, `models/ggml/ggml-quran-ep2-q5_1.bin`, **33 ms mean / 39 p90 per
  300 ms chunk**. Two contexts pooled (live + shadow). `Stream.close()` must be called when discarding a Stream or the
  pool empties (this crashed the web page on Reset once; fixed). Free contexts at exit (atexit) or Metal aborts.
- `torch`: own fused PyTorch/MPS implementation of the causal encoder (block mask: first call 2 blocks, then 1; no
  mask needed after because each block sees all past + itself) and a cached decoder. 51 ms mean. Encoder ~30 ms is
  memory-bound (1.46 GB fp16 weights per chunk; int8/int4 matmuls on MPS were not faster).

## Results
- Single 21 s ayah: exact reference text.
- Fussilat Taraweeh 15 min (`data/taraweeh-1446-deecho/041.flac`), cpp q5_1: 124 handovers, 0 forced, 0 dropped
  words, word accuracy vs surah 41 text 96.8% (torch fp16: 124 handovers, 97.9%). Remaining inserted phrases checked
  at joins were real reciter repeats (decoded the same in a slice with no handover). q5_1 costs ~1% accuracy.
- Decoder-before-cache timings: 73-97 ms/step growing with window; after: 16-24 ms flat.
- The first PyTorch version of the decoder re-ran all tokens and re-projected all encoder frames per token (3 passes).

## Model / files
- Checkpoint: HF `Luxbg/quran-turbo-streaming-lora` -> `optA-full/ckpts/checkpoint/ep2-end-step34722-wer0.86.ckpt`
  (r128 attn + r128 MLP run, epoch-2 end). Local copy `ckpt_ep2/`. The older rank-16 run (`mac_test/final.ckpt`,
  step 26010) is a different model. Load with `quran.streaming_io.load_trained` (cfg is inside the ckpt).
- Pipeline used: `python -m quran.export --base models/quran-turbo.pt --lora <ckpt> --out models/quran-ep2.pt --dtype
  float16` -> `whisper.cpp/models/convert-pt-to-ggml.py` (needs a dir containing `whisper/assets` -> `whisper_rt/assets`)
  -> `whisper.cpp/build-opt/bin/whisper-quantize in out q5_1`.
- `tier0/stream.py` (engine, CLI `--mic` / `--wav`), `tier0/web.py` (mic -> http://localhost:8780, Uthmani font
  `~/Library/Fonts/UthmanicHafs_V22.ttf`, Reset button), `tier0/eval_joins.py` (aligns transcript to a surah and lists
  inserted/dropped/changed words with JOIN annotations; `python tier0/eval_joins.py out.txt 41`, needs `out.json`).
- Scratch/analysis scripts in `tier0/out/` (prof.py, revs.py, dbg.py, old `stream_before_fast.py`).
- Run: `.venv/bin/python tier0/web.py` (use the repo `.venv`; system python has no torch). `pkill -f tier0/web.py`
  releases the mic. `--no-bidi` for terminals that do their own RTL.

## Gotchas
- Streaming mel (`SpectrogramStream`) uses a running max clamp and 40-sample lookahead per block; windows must feed it
  chunk by chunk (audio[0:4840], then [k*4800+40 : (k+1)*4800+40]).
- Tokenizer: `num_languages` 100 and 101 give identical ids; special ids sot 50258, ar 50272, transcribe 50360,
  notimestamps 50364, startofprev 50362, eot 50257. Text tokens are < eot; mask everything above.
- cpp encoder: skip encoding block 0 alone; first real call is blocks 0+1 together (n_ctx 30, f0=0), then f0 = frames done.
- Flash attention must stay off in whisper.cpp (cross-attn reads padded rows).
- One heavy job at a time on the 18 GB Mac.
- Cleanup done this session (hash-verified on HF): merged exports, extra ggml files, `hf_work/ckpt_probe`,
  `runs-smoke/{optA,ckpts,cos}`, `mac_test/{final,step24900}.ckpt`. Kept: `models/quran-turbo.pt` (base),
  `models/ggml/ggml-quran-stream-24900-q5_1.bin`, `mac_test/latest.ckpt` (not on HF).

## Not done / next
- Word-to-screen lag (speech to white text) has not been measured; compute is 33 ms but the user-visible lag also
  includes chunk 300 ms + lookahead + settle rule.
- Ablations of prompt (`--no-prompt`) and lead-in (`--pad 0`) on the full file; other reciters, fast recitation, heavy echo.
- Zero-shot position extend/wrap/interpolate test on a 45 s clip.
- Tier 1 LoRA crop-start finetune; Tier 2 local-attention + wrapped positions.
- Port into the Swift app (the cpp backend logic transfers; encoder cache needs the shadow-context pattern).
- Hard cut at 26 s when no spot validates ("FORCED") picks the best-scoring candidate, which could double/drop a
  word; never triggered on Fussilat but untested on other audio.
