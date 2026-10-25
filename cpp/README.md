# whisper.cpp streaming runtime

Patched whisper.cpp (base commit 0c7be69) for the block-causal streaming model:
- `whisper_set_encoder_causal`: block-causal encoder self-attention mask.
- `whisper_encode_stream(f0, f1)`: encodes only frames [f0, f1), K/V of earlier frames from a per-layer cache.
- `whisper_decode_logits_from`: decoder logits for every position from an index (rollback check).

Setup (once):

```bash
git clone https://github.com/ggml-org/whisper.cpp && cd whisper.cpp && git checkout 0c7be69
git apply ../cpp/whisper.cpp-streaming.patch && cp ../cpp/qs_shim.c .
cmake -S . -B build -DGGML_METAL=ON -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target whisper
clang -shared -O2 -Iinclude -Iggml/include qs_shim.c -Lbuild/bin -lwhisper -Wl,-rpath,@loader_path -o build/bin/libqs.dylib
```

Model: `python -m quran.export --base models/quran-turbo.pt --lora <ckpt> --out x.pt --dtype float16`, then
`whisper.cpp/models/convert-pt-to-ggml.py x.pt <dir with whisper/assets -> whisper_rt/assets> models/ggml`.

Measured on M3 Pro, step-24,900 model, 300 ms chunks: 41-79 ms mean per chunk (max 130 ms on a 28 s ayah),
transcripts identical to re-encoding the whole segment each chunk. Flash attention must stay off for now: the
decoder's cross-attention reads padded rows past the current audio length.
