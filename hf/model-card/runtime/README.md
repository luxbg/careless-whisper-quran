# whisper.cpp streaming runtime

`whisper.cpp-streaming.patch` applies to whisper.cpp at commit `0c7be69` and adds:

- `whisper_set_encoder_causal(ctx, block, extra_blocks)`: block-causal encoder self-attention.
- `whisper_encode_stream(ctx, f0, f1, block, extra_blocks, n_threads)`: encodes only encoder frames `[f0, f1)` of the
  mel set with `whisper_set_mel`, reusing cached keys and values of earlier frames, and fills the decoder's
  cross-attention cache for frames `[0, f1)`.
- `whisper_decode_logits_from(ctx, tokens, n_tokens, n_past, n_threads, first_logit)`: like `whisper_decode`, with
  logits for every position from `first_logit` on.
- `whisper_set_audio_ctx`, and two debug readers (`whisper_debug_get_embd_enc`, `whisper_debug_get_embd_conv`).

`qs_shim.c` exposes model loading to Python through ctypes (`whisper_context_params` is passed by value).

## Build (macOS, Apple silicon)

```bash
git clone https://github.com/ggml-org/whisper.cpp && cd whisper.cpp && git checkout 0c7be69
git apply whisper.cpp-streaming.patch
cmake -S . -B build -DGGML_METAL=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target whisper whisper-quantize
clang -shared -O2 -Iinclude -Iggml/include qs_shim.c -Lbuild/bin -lwhisper -Wl,-rpath,@loader_path -o build/bin/libqs.dylib
```

## Models

`../ggml/` holds the step-24,900 model with the adapters folded in: f16 (1.6 GB) and q5_1 (624 MB). To build one from
another checkpoint: `python -m quran.export --base extras/quran-turbo.pt --lora <ckpt> --out merged.pt --dtype float16`,
then whisper.cpp's `models/convert-pt-to-ggml.py merged.pt <dir containing whisper/assets> <out_dir>`, then
`whisper-quantize` for 8- or 5-bit.

## Running

`quran/stream_cpp.py` (in the code repository) implements the streaming decode loop on top of these calls;
`quran/live_mic.py` adds microphone capture and a live web page. Set `QS_LIB_DIR` to the build's `bin` directory.
Keep flash attention off: with it, the decoder's cross-attention reads padded rows past the current audio length.

Measured on an Apple M3 Pro, 300 ms chunks, 20 test clips: 50 ms per chunk mean in f16, 41 ms in q5_1, transcripts
identical to re-encoding the whole segment each chunk.
