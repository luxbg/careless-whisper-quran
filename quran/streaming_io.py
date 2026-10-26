"""Load a trained streaming model (frozen base .pt + LoRA-only Lightning
checkpoint) and merge LoRA back into plain Whisper weights for export."""
from pathlib import Path
from typing import Optional

import torch

import whisper_rt
from whisper_rt.streaming_model import LoraLinearLayer, StreamingWhisper


@torch.no_grad()
def fold_lora(model: StreamingWhisper) -> StreamingWhisper:
    """Fold each LoRA delta into its base Linear and switch the LoRA path off. The LoRA layer rebuilds
    A @ B (a full in x out matrix) on every call, which roughly doubles inference cost; folded, it's free.
    Inference only: training needs the separate A/B."""
    from whisper_rt.streaming_model import LoraLinearLayer
    for m in model.modules():
        if isinstance(m, LoraLinearLayer) and m.aggregate_lora:
            lora = m.lora_layer
            m.base_layer.weight += ((lora.lora_A @ lora.lora_B) * lora.scale).T.to(m.base_layer.weight.dtype)
            m.turn_off_lora()
    return model


def load_trained(base_pt: Path, lora_ckpt: Optional[Path], device: str = "cpu") -> StreamingWhisper:
    """Base turbo weights + LoRA from a training checkpoint. With lora_ckpt=None
    the LoRA B matrices are zero, i.e. the untrained causal baseline."""
    cfg = {"gran": 15, "rank": 16, "extra_gran_blocks": 1, "random_masking": True}
    lora_state = {}
    if lora_ckpt is not None:
        ckpt = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
        cfg.update(ckpt.get("cfg", {}))
        lora_state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    model = whisper_rt.load_streaming_model_for_train(
        str(base_pt), rank=cfg["rank"], gran=cfg["gran"], extra_gran_blocks=cfg["extra_gran_blocks"],
        mlp_rank=cfg.get("mlp_rank", 0), device="cpu"
    )
    if lora_state:
        missing = [k for k in lora_state if k not in model.state_dict()]
        if missing:
            raise KeyError(f"LoRA keys not in model: {missing[:3]}")
        model.load_state_dict(lora_state, strict=False)
    model.random_masked_model = bool(cfg.get("random_masking", True))
    return model.to(device).eval()


@torch.no_grad()
def merged_state_dict(model: StreamingWhisper) -> dict:
    """Plain OpenAI-layout state dict with W' = W + (A @ B * scale)^T folded in.
    The causal behaviour lives in the attention mask at inference, not the weights,
    so the result loads into any Whisper runtime; it only streams correctly with
    the block-causal encoder mask + encoder KV cache."""
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLinearLayer):
            lora = module.lora_layer
            delta = (lora.lora_A @ lora.lora_B * lora.scale).T  # (out, in) like nn.Linear.weight
            state[f"{name}.weight"] = module.base_layer.weight + delta.to(module.base_layer.weight.dtype)
            if module.base_layer.bias is not None:
                state[f"{name}.bias"] = module.base_layer.bias
    for key, tensor in model.state_dict().items():
        if "lora_layer" in key or "base_layer" in key:
            continue
        state.setdefault(key, tensor)
    return state
