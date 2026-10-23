# Vast.ai runbook

Everything up to "rent" is done and tested on the Mac (CPU). Nothing here has run on a GPU yet.

## 0. You (one time)
- Vast.ai account with credit, `pip install vastai`, then `vastai set api-key <key>` yourself.
- Pick an instance: RTX 4090 (24 GB) or A100/H100; **≥200 GB disk** (EveryAyah FLAC ≈ 45 GB + shard
  cache), ≥16 CPU cores, image `pytorch/pytorch` (CUDA 12.x, cuDNN 9). Interruptible is fine: set the
  on-start script to `bash /workspace/careless-whisper-quran/vast/onstart.sh`.

## 1. Mac → box
```bash
vast/push.sh <ssh-port> <ssh-host>      # repo + gated FastConformer ONNX (~460 MB)
```

## 2. Box: setup + benchmark (~20 min, decides the real cost)
```bash
bash /workspace/careless-whisper-quran/vast/setup.sh   # venv, deps, HF->openai conversion, GPU checks
USD_PER_HOUR=0.34 bash vast/bench.sh                    # prep 2 shards (alignment speed) + 60 timed steps
```
`bench.sh` prints `PREP … s` and two `BENCHMARK {…}` lines with projected hours/$ for the pilot
(24k clips × 1 epoch) and full run (167.8k × 2). If `peak_mem_gb` is near the card's memory, lower
`--batch_size` in `vast/config.sh`.

## 3. Pilot
```bash
bash vast/prep.sh pilot      # val/test every 10th clip, train every 7th; resumable
bash vast/train.sh pilot     # tmux session "train", auto-restarts from last.ckpt
tmux attach -t train         # watch; Ctrl-b d to detach
bash vast/eval.sh pilot      # test subset at 300/600/1000 ms chunks vs untrained baseline
```
Mac: `vast/pull.sh <port> <host>` → `runs/eval-pilot.json` (WER, CER, stable/first commit lag per word).

Go/no-go (agreed bar: lag first): mean stable lag clearly under the app's 0.47 s, CER up to ~2% acceptable.

## 4. Full run
```bash
bash vast/prep.sh full && bash vast/train.sh full && bash vast/eval.sh full
```
Then on the Mac: `python -m quran.export --base models/quran-turbo.pt --lora runs/.../last.ckpt --out models/quran-turbo-stream.pt`.

## Notes
- Checkpoints are LoRA-only (~80 MB), every 300 steps, last 2 + `last.ckpt` kept.
- `prepare_data` deletes each parquet shard after converting it (`EVERYAYAH_DELETE_SHARDS=1`).
- Destroy the instance when done; stopped instances still bill for disk.
