"""EveryAyah parquet shards -> 16 kHz FLAC + word-timing .wrd files + the TSV
manifests training_code reads (wav_path, tg_path, raw_text).

Same filter as the original Quran fine-tune: clips over 30 s are dropped
(187,785 train clips - 19,877 over 30 s = its 167,908). Clips whose text has no
Tanzil match, or whose alignment fails or scores below --min-score, are skipped
and listed in <out>/<split>/skipped-*.tsv.

Resumable: each shard writes its manifest last, so a shard with a manifest is
done and is skipped on rerun (power cut, preempted Vast box).

Usage:
  python -m quran.prepare_data --split validation --out prepared --fc-model-dir fc --workers 8
  python -m quran.prepare_data --split train --every 7 ...   # pilot: every 7th clip (~24k)
  python -m quran.prepare_data --split train --limit 50 ...  # local smoke test
"""
import argparse
import csv
import io
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr
from huggingface_hub import HfFileSystem, hf_hub_download

from quran.align import SAMPLE_RATE, FastConformerAligner
from quran.quran_text import AyahIndex

REPO = "tarteel-ai/everyayah"
MAX_DURATION_S = 30.0
EOT_TAIL_S = 0.5  # training_code adds this after the last word for <|endoftext|>

_aligner = None
_index = None


def _init_worker(fc_model_dir: str, device: str):
    global _aligner, _index
    _aligner = FastConformerAligner(Path(fc_model_dir), device=device)
    _index = AyahIndex()


def _decode(wav_bytes: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE)
    return audio


def _process_shard(job):
    shard_path, shard_no, split, out, every, limit, min_score = job
    split_dir = Path(out) / split
    manifest = split_dir / f"manifest-{shard_no:03d}.tsv"
    if manifest.exists():
        return shard_no, "cached"

    local = hf_hub_download(REPO, shard_path, repo_type="dataset")
    pf = pq.ParquetFile(local)
    rows, skipped = [], []
    clip_no = 0
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg).to_pylist():
            clip_id = f"{shard_no:03d}-{clip_no:05d}"
            clip_no += 1
            if every > 1 and (clip_no - 1) % every:
                continue
            if limit and len(rows) >= limit:
                break
            if row["duration"] > MAX_DURATION_S:
                continue
            text = row["text"].strip()
            assimilated = _index.assimilated_for(text)
            if assimilated is None:
                skipped.append((clip_id, "no_tanzil_match", text))
                continue
            audio = _decode(row["audio"]["bytes"])
            try:
                spans, score = _aligner.word_spans(audio, assimilated)
            except ValueError as e:
                skipped.append((clip_id, f"align_failed: {e}", text))
                continue
            if score < min_score:
                skipped.append((clip_id, f"low_score {score:.3f}", text))
                continue

            audio_path = split_dir / "audio" / row["reciter"] / f"{clip_id}.flac"
            wrd_path = audio_path.with_suffix(".wrd")
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(audio_path, audio, SAMPLE_RATE, format="FLAC")
            # .wrd = "start end word" in samples, read by AlignedTextGridDataset*
            n = len(audio)
            with open(wrd_path, "w", encoding="utf-8") as f:
                for word, span in zip(text.split(), spans):
                    start = min(int(span.start_s * SAMPLE_RATE), n)
                    end = min(max(int(span.end_s * SAMPLE_RATE), start + 1), n)
                    f.write(f"{start} {end} {word}\n")
            rows.append((str(audio_path.resolve()), str(wrd_path.resolve()), text, row["reciter"], f"{row['duration']:.3f}", f"{score:.4f}"))
        if limit and len(rows) >= limit:
            break

    if skipped:
        with open(split_dir / f"skipped-{shard_no:03d}.tsv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerows(skipped)
    tmp = manifest.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    os.replace(tmp, manifest)
    if os.environ.get("EVERYAYAH_DELETE_SHARDS") == "1":
        # keep disk use bounded on the training box: `local` is a snapshot symlink, the data is its target
        target = os.path.realpath(local)
        os.remove(local)
        os.remove(target)
    return shard_no, f"{len(rows)} clips, {len(skipped)} skipped"


def merge_manifests(split_dir: Path):
    header = ["wav_path", "tg_path", "raw_text", "reciter", "duration", "align_score"]
    out = split_dir.parent / f"{split_dir.name}.tsv"
    n = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        for m in sorted(split_dir.glob("manifest-*.tsv")):
            for row in csv.reader(open(m, encoding="utf-8"), delimiter="\t"):
                w.writerow(row)
                n += 1
    return out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "validation", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fc-model-dir", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--every", type=int, default=1, help="keep every Nth clip (pilot subsets)")
    ap.add_argument("--limit", type=int, default=0, help="max clips per shard (smoke tests)")
    ap.add_argument("--shards", type=int, default=0, help="only the first N shards")
    ap.add_argument("--min-score", type=float, default=-1.0, help="drop clips whose mean path log-prob is below this")
    args = ap.parse_args()

    fs = HfFileSystem()
    shards = sorted(p.split(f"{REPO}/", 1)[1] for p in fs.glob(f"datasets/{REPO}/data/{args.split}-*.parquet"))
    if args.shards:
        shards = shards[: args.shards]
    (args.out / args.split).mkdir(parents=True, exist_ok=True)
    jobs = [(s, i, args.split, str(args.out), args.every, args.limit, args.min_score) for i, s in enumerate(shards)]

    with Pool(args.workers, initializer=_init_worker, initargs=(str(args.fc_model_dir), args.device)) as pool:
        for shard_no, status in pool.imap_unordered(_process_shard, jobs):
            print(f"[{args.split}] shard {shard_no:03d}/{len(shards)}: {status}", flush=True)

    out, n = merge_manifests(args.out / args.split)
    print(f"wrote {out} ({n} clips)", file=sys.stderr)


if __name__ == "__main__":
    main()
