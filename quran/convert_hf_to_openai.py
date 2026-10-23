"""Convert a Hugging Face Whisper checkpoint (merged weights, safetensors) into
the OpenAI `whisper` .pt layout that whisper_rt.load_streaming_model_for_train
and whisper.cpp's convert-pt-to-ggml.py both read: {"dims": ..., "model_state_dict": ...}.

Default source is the Quran fine-tune the app ships
(naazimsnh02/whisper-large-v3-turbo-ar-quran, LoRA already merged on HF).

Usage: python -m quran.convert_hf_to_openai --out models/quran-turbo.pt [--repo ...] [--check]
"""
import argparse
import json
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

DEFAULT_REPO = "naazimsnh02/whisper-large-v3-turbo-ar-quran"

# HF -> OpenAI module names, applied in order to the key after the "model." prefix is stripped.
_RENAMES = [
    (r"^encoder\.layers\.", "encoder.blocks."),
    (r"^decoder\.layers\.", "decoder.blocks."),
    (r"\.self_attn\.q_proj\.", ".attn.query."),
    (r"\.self_attn\.k_proj\.", ".attn.key."),
    (r"\.self_attn\.v_proj\.", ".attn.value."),
    (r"\.self_attn\.out_proj\.", ".attn.out."),
    (r"\.self_attn_layer_norm\.", ".attn_ln."),
    (r"\.encoder_attn\.q_proj\.", ".cross_attn.query."),
    (r"\.encoder_attn\.k_proj\.", ".cross_attn.key."),
    (r"\.encoder_attn\.v_proj\.", ".cross_attn.value."),
    (r"\.encoder_attn\.out_proj\.", ".cross_attn.out."),
    (r"\.encoder_attn_layer_norm\.", ".cross_attn_ln."),
    (r"\.fc1\.", ".mlp.0."),
    (r"\.fc2\.", ".mlp.2."),
    (r"\.final_layer_norm\.", ".mlp_ln."),
    (r"^encoder\.layer_norm\.", "encoder.ln_post."),
    (r"^decoder\.layer_norm\.", "decoder.ln."),
    (r"^decoder\.embed_tokens\.weight$", "decoder.token_embedding.weight"),
    (r"^encoder\.embed_positions\.weight$", "encoder.positional_embedding"),
    (r"^decoder\.embed_positions\.weight$", "decoder.positional_embedding"),
]


def dims_from_config(cfg: dict) -> dict:
    return dict(
        n_mels=cfg["num_mel_bins"],
        n_audio_ctx=cfg["max_source_positions"],
        n_audio_state=cfg["d_model"],
        n_audio_head=cfg["encoder_attention_heads"],
        n_audio_layer=cfg["encoder_layers"],
        n_vocab=cfg["vocab_size"],
        n_text_ctx=cfg["max_target_positions"],
        n_text_state=cfg["d_model"],
        n_text_head=cfg["decoder_attention_heads"],
        n_text_layer=cfg["decoder_layers"],
    )


def convert_state_dict(hf: dict) -> dict:
    out = {}
    for key, tensor in hf.items():
        if key == "proj_out.weight":
            continue  # tied to decoder.embed_tokens in both layouts
        if not key.startswith("model."):
            raise KeyError(f"unexpected HF key {key}")
        name = key[len("model."):]
        for pattern, repl in _RENAMES:
            name = re.sub(pattern, repl, name)
        out[name] = tensor
    return out


def convert(repo: str, dtype: torch.dtype) -> dict:
    cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    hf = load_file(hf_hub_download(repo, "model.safetensors"))
    state = {k: v.to(dtype) for k, v in convert_state_dict(hf).items()}
    return {"dims": dims_from_config(cfg), "model_state_dict": state}


def check(ckpt_path: Path):
    """Load into whisper_rt's offline Whisper (strict) and transcribe the first
    EveryAyah validation clip, so a wrong mapping shows up as garbage text."""
    import io

    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    import whisper_rt

    model = whisper_rt.load_model(str(ckpt_path), device="cpu")
    fs = HfFileSystem()
    shard = sorted(fs.glob("datasets/tarteel-ai/everyayah/data/validation-*.parquet"))[0]
    with fs.open(shard, block_size=2**20) as fh:
        row = pq.ParquetFile(fh).read_row_group(0).slice(0, 1).to_pylist()[0]
    audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16_000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16_000)
    result = model.transcribe(audio, language="ar", fp16=False, temperature=0.0)
    print("reference :", row["text"])
    print("converted :", result["text"].strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--check", action="store_true", help="transcribe one EveryAyah clip with the result")
    args = ap.parse_args()

    ckpt = convert(args.repo, getattr(torch, args.dtype))
    # encoder: 2 convs (w+b) + pos emb + 15/block + ln_post; decoder: tok + pos emb + 24/block + ln
    expected = 5 + 15 * ckpt["dims"]["n_audio_layer"] + 2 + 2 + 24 * ckpt["dims"]["n_text_layer"] + 2
    got = len(ckpt["model_state_dict"])
    if got != expected:
        raise AssertionError(f"expected {expected} tensors after conversion, got {got}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"wrote {args.out} ({got} tensors, dims {ckpt['dims']})")
    if args.check:
        check(args.out)


if __name__ == "__main__":
    main()
