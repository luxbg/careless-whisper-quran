# Shared settings for the vast/*.sh scripts. Edit here, not in each script.
ROOT=${ROOT:-/workspace/careless-whisper-quran}
FC_DIR=$ROOT/fc                       # FastConformer ONNX (copied by push.sh; gated on HF)
BASE_PT=$ROOT/models/quran-turbo.pt   # converted by setup.sh
export PREPARED_DIR=$ROOT/prepared
export EVERYAYAH_DELETE_SHARDS=1      # delete each parquet shard after it's converted
export MUAALEM_DELETE_SHARDS=1        # same for Muaalem full-file mode (else ~80 GB of parquets pile up in the HF cache)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1             # logs piped through tee show up live
PY=$ROOT/.venv/bin/python

# Pilot = every 7th train clip (~24k clips, ~120 h); eval splits subsampled 10x (~2k clips each).
PILOT_EVERY=7
EVAL_EVERY=10

# Training (see quran/README.md). One optimizer step per batch with --shared_encoder.
# Measured on a 4090: batch 4 = 2.0 clips/s (6.1 GB), batch 12 = 3.2 clips/s (12.8 GB).
TRAIN_ARGS=(--lora --streaming_train --simulate_stream --random_masking --shared_encoder
  --dataset EVERYAYAH-ALIGNED --size "$BASE_PT" --lang ar
  --batch_size 12 --rank 16 --gran 15 --extra_gran_blocks 1 --num_slices 30
  --learning_rate 1e-4 --precision bf16-mixed --grad_checkpointing --strategy auto
  --num_worker 16 --top_k 2 --out_dir "$ROOT/runs"
  --ckpt auto --ckpt_every_n_steps 300 --val_check_interval 0.25 --limit_val_batches 150)
