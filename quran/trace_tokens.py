"""Per-chunk raw tokens from the streaming decoder for one clip: what was kept, rolled back and added.
python -m quran.trace_tokens --base models/quran-turbo.pt --lora ckpt --wav clip.flac [--ref "text"] [--chunk-ms 300]"""
import argparse

import soundfile as sf
import torch

from quran.eval_streaming import stream_clip
from quran.streaming_io import load_trained
from whisper_rt.tokenizer import get_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--chunk-ms", type=int, default=300)
    ap.add_argument("--look-back", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    model = load_trained(args.base, args.lora, args.device)
    tok = get_tokenizer(True, num_languages=model.num_languages, language="ar", task="transcribe")
    piece = lambda t: tok.decode_with_timestamps([t]) if t >= tok.eot else tok.decode([t])
    audio, _ = sf.read(args.wav, dtype="float32")
    trace = []
    steps = stream_clip(model, audio, args.chunk_ms, 1, 1, args.device, args.look_back, args.max_tokens, trace=trace)

    prev = []
    for (t, compute, text), toks in zip(steps, trace):
        keep = 0
        while keep < min(len(prev), len(toks)) and prev[keep] == toks[keep]:
            keep += 1
        dropped, added = prev[keep:], toks[keep:]
        if dropped or added:
            line = f"{t:6.2f}s {compute * 1000:5.0f}ms  n={len(toks):3d}"
            if dropped:
                line += "  -[" + "|".join(piece(x) for x in dropped) + "]"
            if added:
                line += "  +[" + "|".join(f"{piece(x)}({x})" for x in added) + "]"
            print(line)
        prev = toks
    print("\nFINAL:", steps[-1][2] if steps else "")
    if args.ref:
        print("REF:  ", args.ref)


if __name__ == "__main__":
    main()
