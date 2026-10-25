"""Fold a training checkpoint's LoRA into the base weights and write a plain
OpenAI-layout .pt (+ a .json with the streaming settings it was trained with).

The weights load into any Whisper runtime (whisper.cpp: models/convert-pt-to-ggml.py),
but they only stream correctly with the block-causal encoder mask and encoder
KV cache, which whisper.cpp does not have yet.

Usage: python -m quran.export --base models/quran-turbo.pt --lora runs/.../last.ckpt --out models/quran-turbo-stream.pt [--check]
"""
import argparse
import json
from pathlib import Path

import torch

import whisper_rt
from quran.streaming_io import load_trained, merged_state_dict


def check(base: Path, lora: Path, merged_pt: Path):
    """Merged weights with LoRA off must reproduce base+LoRA logits under the causal mask."""
    import gc

    torch.manual_seed(0)
    tokens = torch.tensor([[50258, 50272, 50360, 50364, 28814, 11082]])
    loaders = [
        lambda: load_trained(base, lora, "cpu"),
        lambda: whisper_rt.load_streaming_model_for_train(str(merged_pt), rank=meta["rank"], gran=meta["gran"],
                                                          extra_gran_blocks=meta["extra_gran_blocks"], device="cpu").eval(),
    ]
    meta, outs, mel = {}, [], None
    for load in loaders:  # one model in memory at a time: two fp32 turbos at once crashed an 18 GB Mac
        m = load()
        meta = meta or {"rank": m.rank, "gran": m.gran, "extra_gran_blocks": m.extra_gran_blocks}
        mel = torch.randn(1, m.dims.n_mels, 600) if mel is None else mel
        with torch.no_grad():
            m.encoder._use_mask(True)
            outs.append(m.decoder(tokens, m.encoder(mel, index=[0, 300], mask=True)))
        del m
        gc.collect()
    diff = (outs[0] - outs[1]).abs().max().item()
    print(f"max |logit diff| merged vs LoRA: {diff:.2e}")
    if diff > 1e-3:
        raise AssertionError("merge mismatch")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    model = load_trained(args.base, args.lora, "cpu")
    dtype = getattr(torch, args.dtype)
    state = {k: v.to(dtype) for k, v in merged_state_dict(model).items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"dims": model.dims.__dict__, "model_state_dict": {k: v.detach().contiguous() for k, v in state.items()}}, args.out)
    ckpt = torch.load(args.lora, map_location="cpu", weights_only=False)
    meta = {**ckpt.get("cfg", {}), "lora_ckpt": str(args.lora), "global_step": ckpt.get("global_step"),
            "note": "needs block-causal encoder mask + encoder KV cache to stream"}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {args.out} ({len(state)} tensors) + {args.out.with_suffix('.json').name}")
    if args.check:
        if args.dtype != "float32":
            print("note: --check compares against float32 weights; use --dtype float32 for a tight check")
        check(args.base, args.lora, args.out)


if __name__ == "__main__":
    main()
