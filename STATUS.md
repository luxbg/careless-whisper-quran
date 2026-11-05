# Status — 2026-10-25 ~02:45 UTC

**Next: train on Muaalem (`obadx/muaalem-annotated-v3`) only — full plan in `docs/plan-muaalem.md`.** HF repo reorganized with model card + reports (sources in `hf/`).


Vast box 57399196 DESTROYED (credit left $6.14). Everything is on HF:
- `Luxbg/quran-turbo-streaming-lora` (private): all checkpoints (`epoch_eval/`: epoch0, snap=17.4k, snap2=21.3k, snap3=22.8k, snap4=24.9k BEST, final), evals with per-clip transcripts, val dumps, logs, `extras/` (FastConformer ONNX, base quran-turbo.pt).
- `Luxbg/quran-everyayah-aligned` (private dataset): prepared data as tars (40 GB).

Best checkpoint: step 24,900 (`mac_test/step24900.ckpt`): val corrected CER 0.59%, streaming 600 ms restart-tolerant CER 0.70%, 300 ms 1.25%.

Mac runtime: whisper.cpp patch in `cpp/` (causal encoder mask, encoder + cross-attn cache, decode logits API), engine `quran/stream_cpp.py`, live page `quran/live_mic.py` (default engine cpp). q5_1 model: 300 ms chunk ~41 ms mean on M3 Pro, CER unchanged vs f16. Breakdown: encoder 28 ms, decoder re-check pass 16 ms (all tokens), new tokens 2.5x2.6 ms. Next: re-check only last ~9 tokens, cut encoder per-call overhead. Optimized build = `whisper.cpp/build-opt` (QS_LIB_DIR).

## Running now (Vast instance 57399196, RTX 4090 24 GB, Quebec, on-demand $0.634/h)
- SSH: `ssh -p 42953 -i ~/.ssh/vastai_quran root@142.112.39.215` (wrapper used by Claude: scratchpad `box.sh`)
- tmux `final`: 300-clip streaming eval of pilot ckpt with rollback 8 + cap 8 (`runs/grid/full_lb8_mt8.json`),
  plus 100-clip cap checks `lb8_mt5`, `lb8_mt12` → `runs/final.log`.
- tmux `full`: `vast/full.sh final` — waits for `final` to end, then: rm pilot train manifests, `prep.sh full`
  (all shards already in HF cache, no download), `hf_sync.sh`, `train.sh full` (2 epochs, ~27.9k steps, ~29 h),
  `eval.sh full` (300/600 ms, `--look-back 8 --max-tokens 8`). Log `runs/full.log`. Est. ~$20; credit was $25.95.
- HF: private repo `Luxbg/quran-turbo-streaming-lora` (pilot ckpts, logs, eval JSON; full run syncs every 10 min).
- Box is logged into HF by the user (token pasted in chat — user should rotate it after the run).

## Pilot results (22,425 clips, 1 epoch, bs 12, 2.1 h)
- Validation (teacher-forced, 300 ms mask) CER 4.31 → 2.90 → 2.47 → **2.15%**, WER 14.3%.
- First streaming eval (300 test clips, upstream decode): 300 ms CER 9.3% / lag median 0.12 s;
  600 ms 7.5% / 0.28 s; 1000 ms 11.4% / 0.52 s. Untrained baseline garbage.
- Causes found: decoder repeated phrases (only last 2 tokens re-checked, up to 28 tokens appended per chunk),
  30 s clips padded past window → context reset, lag metric compared words by position.
- Fixed: 30 s cap, difflib-aligned lag, `n_tokens_look_back` guard, new `max_tokens_per_chunk`, `no_repeat_ngram`.
- Decode grid (100 clips): best **rollback 8 + cap 8**: 300 ms CER 5.45% WER 16.8% lag med 0.14 s;
  600 ms CER 4.99% WER 14.3% lag med 0.32 s. Cap 5 @600: CER 4.6% but lag 0.40 s (worse). Repeat filter
  (nr12) helps less and blocks legit repeats (e.g. 4:113). 300-clip run at 150 clips: CER 4.8% @300 ms.
- Go/no-go: lag passes (vs app 0.47 s); CER ~5% vs ~2% bar → full run projected model CER ~0.8–1.8%;
  remaining gap is decoding.

## Measured facts
- EveryAyah train 829 h / 187,785 clips (≤30 s: 167,908); text = Tanzil simple; matched to assimilated for
  FastConformer alignment (99.95%); FC emits last token on last frame → last-word end from energy.
- 4090 training: bs4 2.0 clips/s 6.1 GB; bs12 3.2 clips/s 12.8 GB. Streaming compute 31–47 ms/chunk (PyTorch).
- Prep: ~7.7 clips/s incl downloads; with token, pilot prep (all shards downloaded) ~15 min.

## Known issues / later
- HF cache: fixed — `EVERYAYAH_DELETE_SHARDS` now deletes the blob; `vast/clean_hf_cache.sh` runs after prep (tmux `cleanup` on box watches full.log).
- whisper.cpp has no causal-encoder/KV-cache streaming runtime yet (needed for the app).
- No held-out-voice test yet: tarteel-ai/tlog (gated, user must accept terms) or app mistake fixtures.
- Destroy the Vast instance when the full run + eval are done (stopped instances still bill disk).
- Decoder TODO (after full run): end-of-stream truncation — last word(s) of long ayat cut (e.g. «لَعَلَّه»); keep decoding final chunk until EOT. Mac MPS PyTorch: ~205 ms/300 ms chunk (RTF 0.8), step-15k ckpt CER 2.8% on 20 clips (`mac_test/`).
- Reciter restarts: test refs are ayah text, reciters repeat phrases (confirmed by ear on 2 clips) → model's correct repeat scored as error. Eval now also reports `restart_tolerant` CER/WER (drops 1 copy of an adjacent repeated span ≥2 words not in ref). Step-17.4k snapshot: 300 ms CER 2.02% raw / 1.16% tolerant; 600 ms 1.71% / 1.00%. Caveat: also hides decoder-made duplicates. Training .wrd for such clips are aligned to text without the repeat (noisy labels) — consider filtering later.
- Training labels with reciter restarts (~2%): flag via offline transcript of each train clip + collapse_restarts; drop or rewrite ref with repeat + re-align. Only with a future retrain.
- LR: plateau scheduler steps per epoch (patience 2) → constant 1e-4 all run, no decay. Val step 19.5k: CER 1.13% / loss 0.0252 (all up vs 16.3k). User: let it finish. Plan at end: streaming eval final vs `runs/epoch_eval/snap.ckpt` (17.4k, on HF) vs `epoch0.ckpt` (rerun for restart-tolerant), keep best; if final not best, optional short low-LR decay top-up from best (~1–2 h). Future runs: warmup + cosine/linear decay.
- Val CER rise explained (per-clip dump, `VAL_DUMP=path`): step 21.3k predicts EOT early (empty/cut pred) on 8 of 1,800 val clips, mostly the longest ayat (209–266 chars, near the 448-token label cap, `datasets_classes.py` truncates labels → no EOT). Without those 9 clips: 21.3k CER 0.66% / WER 4.9% vs epoch1 0.78% / 5.5% → model improving. Watch in streaming eval: early EOT on long ayat may cause late stalls/truncation.
- **Retrain item (C): long-form sliding window.** Streaming is capped at 30 s (n_audio_ctx 1500 slots, cross-attn cache, 448-token decoder cap ≈ 40 s of text). The Quran app currently works around it by re-encoding the last ~15 s with the text kept (no model change). Proper fix: train with attention limited to the last W s (e.g. 15 s) and relative or wrapped encoder positions, a matching text window (drop tokens whose audio left the window), on long-form audio (consecutive ayat / ayat longer than 30 s, e.g. 2:282), so the runtime can slide the encoder cache instead of re-encoding. Needs whisper.cpp ring-buffer cache + cross-attn mask.
- Audio quality: EveryAyah HF audio identical to prepared (checked bit-exact). Some reciters band-limited (menshawi 0% energy >4 kHz, likely low-bitrate source); worst val clips = bad recordings. Future: re-source best-bitrate versions from everyayah.com or tag low-quality reciters, report separately.

## App integration (2026-10-25)
Quran repo branch `causal-whisper-streaming`: see memory note causal-whisper-app-branch. App uses step 24,900 q5_1 through the patched whisper.cpp (vendor rebuilt from ./whisper.cpp). Next: decoder re-check pass on KV cache (only last ~9 tokens), then encoder overhead.
