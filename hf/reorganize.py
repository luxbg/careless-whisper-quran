"""Reorganize Luxbg/quran-turbo-streaming-lora in one commit. Checkpoints are copied server-side (no re-upload);
small files are re-added from the local mirror in hf_work/remote; old paths are deleted (still in git history).
python hf_work/reorganize.py [--go]"""
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi

REPO = "Luxbg/quran-turbo-streaming-lora"
HERE = Path(__file__).parent
REMOTE, CARD = HERE / "remote", HERE / "card"
RUN = "LoRA_streamed_whisper_quran-turbo_EVERYAYAH-ALIGNED_12_{}_random-masking30_LR-0.0001_r16_g15_eg1_top2_full-streamTrue_random-orderFalse_fraction1"
FULL, PILOT = f"ckpts/{RUN.format('full')}", f"ckpts/{RUN.format('pilot')}"

COPY = {  # old path -> new path (LFS, server-side)
    "epoch_eval/snap4.ckpt": "checkpoints/step-24900/lora.ckpt",
    "epoch_eval/final.ckpt": "checkpoints/step-26010-final/lora.ckpt",
    "epoch_eval/snap3.ckpt": "checkpoints/step-22800/lora.ckpt",
    "epoch_eval/snap2.ckpt": "checkpoints/step-21300/lora.ckpt",
    "epoch_eval/snap.ckpt": "checkpoints/step-17400/lora.ckpt",
    f"{FULL}/checkpoint/checkpoint-epoch=0001.ckpt": "checkpoints/step-16257/lora.ckpt",
    "epoch_eval/epoch0.ckpt": "checkpoints/step-13004-epoch1/lora.ckpt",
    f"{FULL}/checkpoint/checkpoint-epoch=0000.ckpt": "checkpoints/step-09753/lora.ckpt",
    f"{PILOT}/steps_checkpoint/last.ckpt": "checkpoints/pilot/lora.ckpt",
}
MOVE = {  # small files: old path -> new path (re-added from the local mirror)
    "eval-full.json": "results/streaming/step-26010-final.json",
    "grid/snap4_lb8_mt8.json": "results/streaming/step-24900.json",
    "grid/snap3_300.json": "results/streaming/step-22800-300ms.json",
    "grid/snap3_600.json": "results/streaming/step-22800-600ms.json",
    "grid/snap_lb8_mt8.json": "results/streaming/step-17400.json",
    "grid/epoch0_lb8_mt8.json": "results/streaming/step-13004-epoch1.json",
    "eval-pilot.json": "results/streaming/pilot-initial-decoder.json",
    "eval-baseline.json": "results/streaming/causal-mask-no-adapters.json",
    **{f"grid/{n}.json": f"results/decode-grid/pilot-{n.replace('_', '-')}.json"
       for n in ["lb2", "lb4", "lb8", "lb4_nr12", "lb4_mt8", "lb8_mt5", "lb8_mt8", "lb8_mt12"]},
    **{f"epoch_eval/dumppw_{o}.jsonl": f"results/validation/{n}.jsonl" for o, n in [
        ("epoch0", "step-13004-epoch1"), ("snap", "step-17400"), ("snap2", "step-21300"), ("snap3", "step-22800"),
        ("snap4", "step-24900"), ("final", "step-26010-final")]},
    f"logs/{RUN.format('full')}/{RUN.format('full')}/version_0/metrics.csv": "logs/training/metrics-full.csv",
    f"logs/{RUN.format('full')}/{RUN.format('full')}/version_0/hparams.yaml": "logs/training/hparams-full.yaml",
    f"logs/{RUN.format('pilot')}/{RUN.format('pilot')}/version_0/metrics.csv": "logs/training/metrics-pilot.csv",
    f"logs/{RUN.format('pilot')}/{RUN.format('pilot')}/version_0/hparams.yaml": "logs/training/hparams-pilot.yaml",
    "full.log": "logs/console/full-run.log", "pilot.log": "logs/console/pilot.log",
    "bench.log": "logs/console/benchmark.log", "bench-train.log": "logs/console/benchmark-train-bs4.log",
    "bench-train-12.log": "logs/console/benchmark-train-bs12.log", "grid.log": "logs/console/decode-grid.log",
    "final.log": "logs/console/pilot-final-eval.log", "after.log": "logs/console/post-run-checks.log",
    "cleanup.log": "logs/console/cache-cleanup.log", "hf_sync.log": "logs/console/hf-sync.log",
    "hf_all.log": "logs/console/hf-upload-extras.log", "hf_data.log": "logs/console/hf-upload-dataset.log",
    "final_upload.log": "logs/console/final-upload.log",
    "epoch_eval/eval.log": "logs/console/eval-step-13004.log", "epoch_eval/snap.log": "logs/console/eval-step-17400.log",
    "epoch_eval/snap4.log": "logs/console/eval-step-24900.log", "epoch_eval/val.log": "logs/console/validate-1.log",
    "epoch_eval/valtrend.log": "logs/console/validate-trend.log",
    **{f: f"logs/scripts/{Path(f).name}" for f in ["grid.sh", "final_eval.sh", "hf_data.sh", "after_par.sh",
       "epoch_eval/run.sh", "epoch_eval/run_snap.sh", "epoch_eval/run_snap4.sh", "epoch_eval/val.sh",
       "epoch_eval/valdump.sh", "epoch_eval/valtrend.sh"]},
}
KEEP = {".gitattributes", "extras/fastconformer-quran-onnx/model.onnx", "extras/fastconformer-quran-onnx/tokenizer.model",
        "extras/fastconformer-quran-onnx/tokens.txt", "extras/quran-turbo.pt"}


def main():
    go = "--go" in sys.argv
    api = HfApi()
    existing = {f.path for f in api.list_repo_tree(REPO, recursive=True) if hasattr(f, "size")}
    ops, missing = [], []
    for old, new in COPY.items():
        (ops.append(CommitOperationCopy(src_path_in_repo=old, path_in_repo=new)) if old in existing else missing.append(old))
    for old, new in MOVE.items():
        local = REMOTE / old
        (ops.append(CommitOperationAdd(path_in_repo=new, path_or_fileobj=str(local))) if local.exists() else missing.append(old))
    for f in sorted(CARD.rglob("*")):
        if f.is_file():
            ops.append(CommitOperationAdd(path_in_repo=str(f.relative_to(CARD)), path_or_fileobj=str(f)))
    new_paths = {o.path_in_repo for o in ops}
    deletes = sorted(existing - KEEP - new_paths)
    ops += [CommitOperationDelete(path_in_repo=p) for p in deletes]
    unaccounted = sorted(existing - KEEP - set(COPY) - set(MOVE))
    print(f"copy {len(COPY)}, add {sum(isinstance(o, CommitOperationAdd) for o in ops)}, delete {len(deletes)}; missing {missing}")
    print("deleted without a new home:", unaccounted)
    if go:
        info = api.create_commit(REPO, ops, commit_message="Reorganize: model card, reports, named checkpoints, results, logs, runtime")
        print(info.commit_url)


if __name__ == "__main__":
    main()
