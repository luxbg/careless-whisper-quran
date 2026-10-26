import random
from typing import Callable, List, Sequence

from torch.utils.data import Sampler


class BucketBatchSampler(Sampler[List[int]]):
    """Batches of similar-length clips. The encoder runs up to the batch's longest clip and the decoder
    gets ~one slice per 0.5 s of it, so a batch costs about its longest clip: random batches of short
    Muaalem segments (median 6 s) pay for their p90 (~14 s).

    Per epoch (seeded by seed + epoch): shuffle, cut into pools of `pool` batches, sort each pool by
    duration, split into batches (the pool's last partial batch is dropped), shuffle the batch order.
    `start_step()` (batches already trained, read when the first epoch starts: Lightning builds the
    dataloader before it restores a checkpoint) sets the epoch and skips its finished batches, so a
    mid-epoch resume continues where it left off instead of replaying the epoch's start."""

    def __init__(self, durations: Sequence[float], batch_size: int, seed: int,
                 start_step: Callable[[], int] = lambda: 0, pool: int = 64):
        self.durations = list(durations)
        self.batch_size = batch_size
        self.seed = seed
        self.start_step = start_step
        self.epoch = None
        self.skip = 0
        self.pool = pool

    def batches(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch)
        idx = list(range(len(self.durations)))
        rng.shuffle(idx)
        out, size = [], self.batch_size * self.pool
        for p in range(0, len(idx), size):
            chunk = sorted(idx[p:p + size], key=lambda i: self.durations[i])
            out += [chunk[b:b + self.batch_size] for b in range(0, len(chunk) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(out)
        return out

    def __iter__(self):
        if self.epoch is None:
            done = self.start_step()
            n = len(self.batches(0))
            self.epoch, self.skip = done // n, done % n
            print(f"bucketed batches: {n}/epoch, starting epoch {self.epoch} at batch {self.skip}", flush=True)
        b = self.batches(self.epoch)[self.skip:]
        self.epoch, self.skip = self.epoch + 1, 0
        return iter(b)

    def __len__(self):
        return len(self.batches(self.epoch or 0))
