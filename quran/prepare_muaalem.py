"""Muaalem (obadx/muaalem-annotated-v3) parquet files -> 16 kHz FLAC + .wrd word timings + TSV manifests,
same format as quran.prepare_data (EveryAyah), so training_code reads both.

Labels: quran.muaalem (EveryAyah spelling from each segment's word span; isti'adha / bismillah fixed text;
sadaka segments dropped). Word timings: FastConformer forced alignment with the assimilated spelling, word for
word (quran_text.AyahIndex; isti'adha has no idgham to assimilate).

Splits (user decisions 2026-10-25), by segment, deterministic:
  test_unseen  reciters 5 (Ahmed Mohamed Amer) and 13 (Ibrahim Al-Akhdar): never trained on
  validation   1% of the other reciters' segments (hash of moshaf + segment index)
  train        the rest
Extra manifest columns (reciter_id, moshaf_id, style, match_ratio, segment) allow filtering at train/eval time.

Resumable per parquet file (manifest written last). Usage:
  python -m quran.prepare_muaalem --out prepared-muaalem --fc-model-dir fc --workers 8 [--moshafs 0.0 5.0] [--limit 20]
"""
import argparse
import csv
import hashlib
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
from quran.muaalem import ISTIADHA, MuaalemLabeler
from quran.quran_text import AyahIndex

REPO = "obadx/muaalem-annotated-v3"
MAX_DURATION_S = 30.0
UNSEEN_RECITERS = {5, 13}
VAL_PERCENT = 1
STYLE = {  # moshaf_metadata recitation_speed
    "0.0": "murattal", "0.1": "above_murattal", "0.2": "mujawad", "0.3": "above_murattal", "1.0": "murattal",
    "2.0": "mujawad", "2.1": "murattal", "3.0": "murattal", "4.0": "murattal", "5.0": "murattal",
    "6.0": "above_murattal", "7.0": "murattal", "8.0": "murattal", "9.0": "murattal", "11.0": "murattal",
    "12.0": "murattal", "13.0": "murattal", "19.0": "murattal", "22.0": "murattal", "24.0": "murattal",
    "25.0": "hadr", "26.0": "murattal", "26.1": "murattal", "27.0": "murattal", "28.0": "murattal",
    "29.0": "murattal", "30.0": "murattal",
}
COLUMNS = ["wav_path", "tg_path", "raw_text", "reciter", "duration", "align_score",
           "reciter_id", "moshaf_id", "style", "match_ratio", "segment"]
SPLITS = ("train", "validation", "test_unseen")

_aligner = _labeler = _index = None


def split_of(reciter_id: int, moshaf: str, segment: str) -> str:
    if reciter_id in UNSEEN_RECITERS:
        return "test_unseen"
    h = int(hashlib.md5(f"{moshaf}/{segment}".encode()).hexdigest(), 16) % 100
    return "validation" if h < VAL_PERCENT else "train"


def _init_worker(fc_model_dir: str, device: str):
    global _aligner, _labeler, _index
    _aligner = FastConformerAligner(Path(fc_model_dir), device=device)
    _labeler = MuaalemLabeler()
    _index = AyahIndex()


def assimilated(row) -> str:
    """Assimilated spelling, word for word with the label (FastConformer's training spelling)."""
    parts = []
    if row["has_istiaatha"]:
        parts.append(ISTIADHA)
    if row["has_bismillah"]:
        parts.append(_index.texts[(1, 1)])
    if row["has_quran"]:
        ws = _labeler.quran_words(row["start_span"], row["end_span"])
        parts.append(" ".join(_index.texts[k].split()[j] for k, j in ws))
    return " ".join(parts)


def _decode(audio: dict) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return soxr.resample(x, sr, SAMPLE_RATE) if sr != SAMPLE_RATE else x


def _process(job):
    path, out, limit, min_score = job
    moshaf = path.split("/")[0].removeprefix("moshaf_")
    tag = path.replace("/", "__").removesuffix(".parquet")
    done = Path(out) / "manifests" / f"{tag}.done"
    if done.exists():
        return path, "cached"
    local = hf_hub_download(REPO, path, repo_type="dataset")
    rows = {s: [] for s in SPLITS}
    skipped = []
    pf = pq.ParquetFile(local)
    for rg in range(pf.num_row_groups):
        for row in pf.read_row_group(rg).to_pylist():
            seg = row["segment_index"]
            if limit and sum(map(len, rows.values())) >= limit:
                break
            if row["duration_seconds"] > MAX_DURATION_S:
                skipped.append((seg, "over_30s", ""))
                continue
            text, why = _labeler.label(row)
            if text is None:
                skipped.append((seg, why, row["imlaey"]))
                continue
            audio = _decode(row["audio"])
            try:
                spans, score = _aligner.word_spans(audio, assimilated(row))
            except ValueError as e:
                skipped.append((seg, f"align_failed: {e}", text))
                continue
            if score < min_score:
                skipped.append((seg, f"low_score {score:.3f}", text))
                continue
            split = split_of(int(row["reciter_id"]), moshaf, seg)
            audio_path = Path(out) / split / "audio" / f"moshaf_{moshaf}" / f"{seg}.flac"
            wrd_path = audio_path.with_suffix(".wrd")
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(audio_path, audio, SAMPLE_RATE, format="FLAC")
            n = len(audio)
            with open(wrd_path, "w", encoding="utf-8") as f:
                for word, span in zip(text.split(), spans):
                    start = min(int(span.start_s * SAMPLE_RATE), n)
                    end = min(max(int(span.end_s * SAMPLE_RATE), start + 1), n)
                    f.write(f"{start} {end} {word}\n")
            rows[split].append((str(audio_path.resolve()), str(wrd_path.resolve()), text,
                                row["reciter_english_name"] if "reciter_english_name" in row else row["reciter_id"],
                                f"{n / SAMPLE_RATE:.3f}", f"{score:.4f}", row["reciter_id"], moshaf,
                                STYLE.get(moshaf, ""), f"{row['match_ratio']:.4f}", seg))
        if limit and sum(map(len, rows.values())) >= limit:
            break

    mdir = Path(out) / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    for s, r in rows.items():
        if r:
            with open(mdir / f"{s}--{tag}.tsv", "w", encoding="utf-8", newline="") as f:
                csv.writer(f, delimiter="\t").writerows(r)
    if skipped:
        with open(mdir / f"skipped--{tag}.tsv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerows(skipped)
    done.write_text("")
    if os.environ.get("MUAALEM_DELETE_SHARDS") == "1":
        target = os.path.realpath(local)
        os.remove(local)
        os.remove(target)
    return path, " ".join(f"{s}={len(r)}" for s, r in rows.items()) + f" skipped={len(skipped)}"


def merge(out: Path):
    for s in SPLITS:
        n = 0
        with open(out / f"{s}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(COLUMNS)
            for m in sorted((out / "manifests").glob(f"{s}--*.tsv")):
                for row in csv.reader(open(m, encoding="utf-8"), delimiter="\t"):
                    w.writerow(row)
                    n += 1
        print(f"wrote {out / s}.tsv ({n} segments)", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fc-model-dir", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--moshafs", nargs="*", default=None, help="moshaf ids, e.g. 0.0 5.0 (default all)")
    ap.add_argument("--files-per-moshaf", type=int, default=0, help="only the first N parquet files of each")
    ap.add_argument("--limit", type=int, default=0, help="max segments per parquet file (smoke tests)")
    ap.add_argument("--min-score", type=float, default=-1.0)
    args = ap.parse_args()

    fs = HfFileSystem()
    files = sorted(p.split(f"{REPO}/", 1)[1] for p in fs.glob(f"datasets/{REPO}/moshaf_*/*.parquet"))
    if args.moshafs:
        files = [f for f in files if f.split("/")[0].removeprefix("moshaf_") in set(args.moshafs)]
    if args.files_per_moshaf:
        by = {}
        for f in files:
            by.setdefault(f.split("/")[0], []).append(f)
        files = [f for v in by.values() for f in v[: args.files_per_moshaf]]
    jobs = [(f, str(args.out), args.limit, args.min_score) for f in files]
    with Pool(args.workers, initializer=_init_worker, initargs=(str(args.fc_model_dir), args.device)) as pool:
        for path, status in pool.imap_unordered(_process, jobs):
            print(f"{path}: {status}", flush=True)
    merge(args.out)


if __name__ == "__main__":
    main()
