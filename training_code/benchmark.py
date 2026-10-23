"""Step timing for `train.py --benchmark N`: N optimizer steps, no validation or
checkpoints, then a projection of a full run from the measured speed."""
import json
import os
import time

import pandas as pd
import torch
from pytorch_lightning.callbacks import Callback


class StepTimer(Callback):
    def __init__(self, warmup: int, batch_size: int, train_tsvs: list, epochs: int, usd_per_hour: float):
        self.warmup = warmup
        self.batch_size = batch_size
        self.train_tsvs = train_tsvs
        self.epochs = epochs
        self.usd_per_hour = usd_per_hour
        self.times = []
        self._t0 = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self._t0)

    def on_train_end(self, trainer, pl_module):
        timed = self.times[self.warmup:] or self.times
        s_per_step = sum(timed) / len(timed)
        clips = sum(len(pd.read_csv(p, sep="\t")) for p in self.train_tsvs)
        steps_per_epoch = clips // self.batch_size
        hours = s_per_step * steps_per_epoch * self.epochs / 3600
        report = {
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "steps_timed": len(timed),
            "s_per_step": round(s_per_step, 3),
            "clips_per_s": round(self.batch_size / s_per_step, 2),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
            "train_clips": clips,
            "epochs": self.epochs,
            "projected_hours": round(hours, 2),
            "projected_usd": round(hours * self.usd_per_hour, 2) if self.usd_per_hour else None,
            "note": "excludes validation passes and dataloader stalls before warmup",
        }
        # e.g. BENCH_PROJECT_CLIPS=24000,167800 -> hours/cost for the pilot and full train sets
        for n in filter(None, os.environ.get("BENCH_PROJECT_CLIPS", "").split(",")):
            h = s_per_step * (int(n) // self.batch_size) * self.epochs / 3600
            report[f"projected_{n}_clips"] = {"hours": round(h, 2), "usd": round(h * self.usd_per_hour, 2) if self.usd_per_hour else None}
        print("BENCHMARK " + json.dumps(report))
