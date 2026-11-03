"""Grouped decoder slices must give the same loss and gradients as the slice loop, on a tiny model with the real layer
counts and the real training step. Also prints tensor ops per step, the CPU cost that grouping is meant to cut.

    .venv/bin/python tests/test_slice_group.py
"""
import collections
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training_code")]

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import whisper_rt.model as wm
import whisper_rt.streaming_model as sm
from whisper_module import LoRAStreamedWhisper as Module

sm.SDPA = sm.FAST = True
EOT = 90
B, T = 3, 30


class CountOps(TorchDispatchMode):
    n = 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        CountOps.n += 1
        return f(*args, **(kwargs or {}))


def make_model():
    torch.manual_seed(0)
    dims = wm.ModelDimensions(n_mels=8, n_audio_ctx=1500, n_audio_state=32, n_audio_head=2, n_audio_layer=32,
                              n_vocab=100, n_text_ctx=448, n_text_state=32, n_text_head=2, n_text_layer=4)
    m = sm.StreamingWhisper(dims, gran=15, rank=4, extra_gran_blocks=1, random_masked_model=True, mlp_rank=4)
    for n, p in m.named_parameters():
        p.requires_grad = "lora" in n
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)  # lora_B starts at zero, which would hide most of the gradient paths
    m.encoder._use_mask(True)
    m.encoder.grad_checkpointing = True
    return m.train()


def make_batch():
    torch.manual_seed(1)
    ends = torch.sort(torch.rand(B, T) * 6, dim=1).values
    ends[0, 20:] = -100  # padding, as a shorter clip in the batch would have
    labels = torch.randint(0, 80, (B, T))
    labels[0, 20:] = -100
    mel = torch.randn(B, 8, 3000)
    return dict(input_ids=mel, teacher_input_ids=mel, labels=labels, dec_input_ids=torch.randint(0, 80, (B, T)),
                endpoints=ends)


def run(model, group, tokens=10 ** 9, kd=1.0, count=False):
    cfg = SimpleNamespace(slice_group=group, slice_group_tokens=tokens, distill_weight=kd, distill_temp=2.0, grad_clip=0,
                          lr_schedule="none", slices_num=30, random_masking=True, self_supervision=False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
    s = SimpleNamespace(cfg=cfg, model=model, tokenizer=SimpleNamespace(eot=EOT), loss_fn=torch.nn.CrossEntropyLoss(ignore_index=-100),
                        optimizers=lambda: opt, manual_backward=lambda l: l.backward(), log=lambda *a, **k: None)
    for name in ("_calc_labels", "_get_sample_points_random_mask", "_teacher_logprobs", "_grouped_slices"):
        setattr(s, name, getattr(Module, name).__get__(s))
    random.seed(0)
    torch.manual_seed(2)
    CountOps.n = 0
    if count:
        with CountOps():
            loss = Module._forward_step_stream_shared(s, make_batch(), "train")
    else:
        loss = Module._forward_step_stream_shared(s, make_batch(), "train")
    return float(loss), {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}, CountOps.n


def rel_diff(a, b):
    return max(float((a[k] - b[k]).norm() / (b[k].norm() + 1e-12)) for k in b)


model = make_model()
for kd in (1.0, 0.0):
    loss0, grads0, _ = run(model, 1, kd=kd)
    assert sum(float(g.abs().sum()) > 0 for g in grads0.values()) > len(grads0) * 0.9, "gradients mostly zero: test proves nothing"
    assert float(next(iter(grads0.values())).abs().sum()) > 0
    for group, tokens in ((2, 10 ** 9), (5, 10 ** 9), (7, 10 ** 9), (30, 10 ** 9), (5, B * T * 2)):
        loss, grads, _ = run(model, group, tokens, kd=kd)
        d = rel_diff(grads, grads0)
        print(f"kd {kd} group {group:2d} cap {tokens:>10}: loss {loss:.6f} vs {loss0:.6f}, worst param grad diff {d:.2e}")
        assert abs(loss - loss0) < 1e-4 * abs(loss0), "loss differs"
        assert d < 2e-3, "gradients differ"

# a wrong mask must fail: this is what the test is for
orig = Module._calc_labels
Module._calc_labels = lambda self, labels, endpoints, index, out=None: orig(self, labels, endpoints, index + 30, out)
_, broken, _ = run(model, 5)
Module._calc_labels = orig
_, good, _ = run(model, 5)
assert rel_diff(broken, good) > 1e-2, "test cannot detect different labels"

base = run(model, 1, count=True)[2]
for group in (5, 10, 30):
    n = run(model, group, count=True)[2]
    print(f"group {group:2d}: {n} ops per step vs {base} ({100 * (1 - n / base):.0f}% fewer)")
print("ok")
