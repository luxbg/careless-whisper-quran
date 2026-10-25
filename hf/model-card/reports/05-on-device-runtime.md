# Report 05: On-device runtime

A causal encoder exists to make streaming cheap: each 300 ms chunk should need only that chunk's computation. This report
covers getting that on an Apple M3 Pro (18 GB). All timings are compute per 300 ms chunk; anything under 300 ms keeps
up with live recitation.

## PyTorch reference loop

Running the reference decoding loop on the Mac's GPU (Metal backend) took 237 ms per chunk on average (204 median,
358 at the 90th percentile; 20 test clips, an earlier checkpoint). Profiling showed why:

- The decoder takes about 80% of the time. The reference loop does not keep the
  decoder's key/value cache, so each new token re-runs the decoder over the entire transcript so far, and a long ayah
  reaches 200+ tokens. Compute per chunk grew from about 250 ms at the start of a 28 s ayah to about 900 ms at its end.
- The adapters were applied unfused: each LoRA layer rebuilt a full 1,280 × 1,280 matrix from its two factors on
  every call. Folding the adapters into the base weights once at load time cut per-chunk time by 23% (408 to 313 ms
  per 600 ms chunk).
- Half precision failed on a data-type mismatch, and the code's existing decoder cache option crashed on one clip and
  truncated another, so neither was usable.

Quantizing would not have helped much here: the time went to recomputation and per-operation overhead, and reading weights
was a small share of it.

## whisper.cpp port

The merged model was exported (fp16, adapters folded) and converted to ggml. Offline transcription in stock
whisper.cpp matched the PyTorch output to within a letter, confirming the conversion. Streaming needed four additions to
whisper.cpp (base commit `0c7be69`), all in `runtime/whisper.cpp-streaming.patch`:

1. Block-causal encoder mask (`whisper_set_encoder_causal`). With the mask in place, the padding beyond the
   current audio can no longer influence earlier frames.
2. Decoder logits for a range of positions (`whisper_decode_logits_from`). The stability rule needs the
   predictions for the last few positions, while stock whisper.cpp returns only the last one.
3. Encoder cache (`whisper_encode_stream`). Only the frames not yet final are encoded; their keys and values go
   into a per-layer cache (keys frame-major, values time-major), and they attend to cached frames from earlier chunks.
   The cache is written to ranges that the same computation never reads, so there is no read-after-write hazard on
   the GPU.
4. Cross-attention cache. The decoder's keys and values for each audio frame are computed once, when the frame is
   encoded, then packed into the layout the decoder expects. Before this, they were recomputed for the whole segment
   every chunk.

The decoding loop itself (`quran/stream_cpp.py`) reproduces the reference rule: one batched decoder pass re-checks the
look-back window against the previous chunk's predictions, and new tokens are then generated one at a time on
whisper.cpp's decoder cache. Within a chunk this is exact, because the audio does not change between those steps.

### Bugs found on the way

- Stale audio in cross-attention. With flash attention on, the decoder's cross-attention reads a buffer padded to
  a multiple of 256 frames, and the padding rows still held audio from an earlier, longer segment. The last word of
  one clip appeared inside the next. Flash attention is disabled until those rows are masked.
- Memory reuse between schedulers. The first version of the cached encoder produced different numbers from the
  full encoder even with caching disabled. Comparing every stage against a PyTorch reference isolated it: the
  convolution output was correct when produced and overwritten by the encoder graph before being read, because the
  two computations are planned by separate memory schedulers. The convolution output is now copied into its own
  buffer; afterwards the cached and full encoders matched to the last bit (maximum difference 0.0).

## Results

20 test clips, 300 ms chunks, step 24,900:

| Runtime | Mean | Median | 90th percentile | Max | CER |
|---|---|---|---|---|---|
| whisper.cpp, re-encoding the segment each chunk (f16) | 250 ms | 196 ms | 522 ms | 897 ms | 1.57% |
| whisper.cpp with encoder and cross-attention cache, f16 | 50 ms | 45 ms | 75 ms | 136 ms | 1.57% |
| same, q8_0 (874 MB) | 43 ms | 38 ms | 65 ms | 120 ms | 1.57% |
| same, q5_1 (624 MB) | **41 ms** | **38 ms** | **60 ms** | **101 ms** | 1.48% |

![On-device streaming cost](figures/mac_runtime.png)

The cached runtime gives transcripts identical to re-encoding, and quantization to 8 or 5 bits cost no accuracy on this
sample. With q5_1 a chunk costs about 7 times less than real time, and the cost no longer grows much with the length
of the ayah.

## Where the remaining time goes

Profile of q5_1 over two long clips:

| Part | Time per chunk |
|---|---|
| Encoder on the new frames, plus cross-attention keys and values | 28 ms |
| Decoder re-check pass over the whole transcript so far (about 100 tokens on average) | 16 ms |
| New tokens: 2.5 decoder calls on average at 2.6 ms each | 6.5 ms |
| Log-mel spectrogram | 0.1 ms |

## Next steps

- Re-run only the look-back window in the re-check pass, reusing the decoder cache for older tokens: about 16 ms
  down to 3 ms, at the cost of a small approximation, since older tokens would keep states computed with slightly less
  audio. CER must be measured before adopting it.
- Reduce the encoder's fixed per-call overhead: 32 layers of small GPU kernels are planned and dispatched for only 15
  new frames.
- Mask the padded cross-attention rows so flash attention can be re-enabled.
- An end-of-stream pass that decodes without the per-chunk token cap, so the last words of a long ayah are never
  dropped when the reciter stops.
- Core ML export for iPhone.

## Live demo

`quran/live_mic.py` captures the microphone, segments recitation at pauses (and before 30 s), streams each segment
through the whisper.cpp runtime, and serves a web page that renders the transcript in the Uthmanic Hafs font, with
compute time per chunk and how far the transcript trails the microphone.
