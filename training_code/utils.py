import argparse
from dataclasses import dataclass


@dataclass(frozen=False)
class Config:
    # DL Args
    learning_rate: float = 0.0005
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-6
    warmup_steps: int = 100
    batch_size: int = 16
    num_worker: int = 16
    num_train_epochs: int = 10
    gradient_accumulation_steps: int = 1
    sample_rate: int = 16000
    ckpt: str = None
    no_logger: bool = False
    dataset: str = None
    name: str = None
    top_k: int = -1
    early_stop: bool = False
    fast_dev_run: int = None
    strategy: str = "ddp"
    seed: int = 3407
    custom_len: int = 0
    lmdb: bool = False
    lmdb_paths: str = None
    self_supervision: bool = False

    # Whisper args
    lang: str = "en"
    size: str = "tiny"

    # LoRA + streaming args
    lora: bool = False
    lora_ckpt: str = None
    rank: int = 16
    mlp_rank: int = 0
    lora_dropout: float = 0.0
    distill_weight: float = 0.0
    distill_temp: float = 1.0
    gran: int = 15
    extra_gran_blocks: int = 1
    sim_stream: bool = False
    uniform_sampling: bool = False
    streaming_train: bool = False
    streaming_fraction: float = 1
    streaming_random: bool = False
    multilingual: bool = False
    slices_num: int = 20
    random_masking: bool = False

    use_from_ft_ckpt: bool = False

    # quran fork
    shared_encoder: bool = False
    grad_checkpointing: bool = False
    grad_clip: float = 1.0
    precision: str = "32-true"
    out_dir: str = "runs"
    ckpt_every_n_steps: int = 500
    val_check_interval: float = 1.0
    limit_val_batches: float = 1.0
    max_steps: int = -1
    benchmark: int = 0
    usd_per_hour: float = 0.0
    validate_ckpt: str = None
    lr_schedule: str = "plateau"
    bucket_batches: bool = False
    min_lr_ratio: float = 0.02
    slice_group: int = 1
    slice_group_tokens: int = 24000

def parse_cmdl():
    # parser
    parser = argparse.ArgumentParser(description="Training whisper models, using different configurations")

    # switches for train.py 
    parser.add_argument('--lora', action="store_true", help="run LoRA training")
    parser.add_argument('--lmdb', action="store_true", help="use lmdb for dataset loading instead of disk reads (if available)")
    parser.add_argument('--no_logger', action="store_true", help="set logger to False")
    parser.add_argument('--use_from_ft_ckpt', action="store_true", help="Use from FT ckpts to resume training for ssl")
    parser.add_argument('--self_supervision', action="store_true", help="Self-supervised training mode")
    
    # variables for trainer
    parser.add_argument('--name', type=str, help="Trained model name", default="model")
    parser.add_argument('--size', type=str, help="Whisper size - can use only [tiny, base, small, medium, large, large-v2]", default="tiny")
    parser.add_argument('--ckpt', type=str, help="ckpt loading to resume training from", default=None)
    parser.add_argument('--fast_dev_run', type=int, help="run few dev runs for sanity checks on lightning trainer", default=None)
    parser.add_argument('--top_k', type=int, help="Top K checkpoints to save, use 1 for the best, -1 for last", default=1)
    parser.add_argument('--early_stop', action="store_true", help="Use early stopping callback")
    parser.add_argument('--custom_len', type=int, help="Number of samples to train on", default=0)
    
    # DL Hyper Parameters
    parser.add_argument('--epochs', type=int, help="Number of training epochs", default=10)
    parser.add_argument('--batch_size', type=int, help="Batch size for training and evaluation. Better be 2^n, where n is a positive integer.", default=16)
    parser.add_argument('--dataset', type=str, nargs='+', help="Name of dataset to load", default=['TIMIT-WORD'])
    parser.add_argument('--learning_rate', type=float, help="Custom learning rate", default=0.0001)
    parser.add_argument('--gacc', type=int, help="Number of gradient accumulation steps", default=1)
    parser.add_argument('--weight_decay', type=float, help="Weight decay factor", default=0.01)
    parser.add_argument('--adam_epsilon', type=float, help="Adam epsilon", default=1e-6)
    parser.add_argument('--warmup_steps', type=int, help="Scheduler warmup steps", default=100)
    parser.add_argument('--num_worker', type=int, help="Data loader workers", default=16)
    parser.add_argument('--strategy', type=str, help="Trainer strategy [ddp, fsdp, ddp_find_unused_parameters_true]", default="ddp")
    
    # LoRA 
    parser.add_argument('--lora_ckpt', type=str, help="ckpt loading (for LoRA training mode only)", default=None)
    parser.add_argument('--rank', type=int, help="LoRA rank", default=16)
    parser.add_argument('--lora_dropout', type=float, help="dropout on LoRA inputs", default=0.0)
    parser.add_argument('--mlp_rank', type=int, help="LoRA rank on the MLP linears (0 = attention only)", default=0)
    parser.add_argument('--distill_weight', type=float, default=0.0,
                        help="--shared_encoder: weight of KL to the base model (LoRA off, full attention, whole clip) "
                             "on tokens already heard; 0 = off")
    parser.add_argument('--distill_temp', type=float, default=1.0, help="distillation softmax temperature")
    parser.add_argument('--gran', type=int, help="Granularity in encoder frames to calc attention on", default=15)
    parser.add_argument('--extra_gran_blocks', type=int, help="How many extra granularity blocks we add on encoder causal block matrix", default=1)
    parser.add_argument('--streaming_fraction', type=float, help="Fraction of the available streaming sample points to train on.", default=1)
    parser.add_argument('--num_slices', type=int, help="Number of slices to divide the streaming data into.", default=20)
    parser.add_argument('--simulate_stream', action="store_true", help="Spectrogram input is simulated to a stream scenario")
    parser.add_argument('--streaming_train', action="store_true", help="Train sequentially on a stream of data.")
    parser.add_argument('--streaming_random', action="store_true", help="Train using random sample points, not sequentially!")
    parser.add_argument('--random_masking', action="store_true", help="Train using random masking.")
    parser.add_argument('--multilingual', action="store_true", help="Train using multilingual dataset, assuming lang field is available.")

    # quran fork
    parser.add_argument('--lang', type=str, help="Transcription language token", default="en")
    parser.add_argument('--shared_encoder', action="store_true", help="With --random_masking: one encoder pass per batch, slice losses averaged into one optimizer step")
    parser.add_argument('--grad_checkpointing', action="store_true", help="Recompute encoder blocks in backward to save memory")
    parser.add_argument('--grad_clip', type=float, help="Gradient norm clip for --shared_encoder (0 = off)", default=1.0)
    parser.add_argument('--precision', type=str, help="Lightning precision, e.g. bf16-mixed", default="32-true")
    parser.add_argument('--out_dir', type=str, help="Root for logs and checkpoints", default="runs")
    parser.add_argument('--ckpt_every_n_steps', type=int, help="Step checkpoint interval (last 2 kept + last.ckpt)", default=500)
    parser.add_argument('--val_check_interval', type=float, help="Lightning val_check_interval (int = steps, float = epoch fraction)", default=1.0)
    parser.add_argument('--limit_val_batches', type=float, help="Lightning limit_val_batches", default=1.0)
    parser.add_argument('--lr_schedule', choices=["plateau", "cosine"], default="plateau",
                        help="plateau: upstream ReduceLROnPlateau per epoch; cosine: linear warmup (--warmup_steps) "
                             "then cosine to --min_lr_ratio x LR at the last step, stepped every optimizer step")
    parser.add_argument('--bucket_batches', action="store_true",
                        help="batches of similar-length clips (needs a duration column in the TSVs)")
    parser.add_argument('--min_lr_ratio', type=float, default=0.02, help="cosine schedule floor, fraction of the LR")
    parser.add_argument('--slice_group', type=int, default=1, help="--shared_encoder: decoder prefixes per pass (same gradients, fewer GPU kernels)")
    parser.add_argument('--slice_group_tokens', type=int, default=24000, help="Max sequences x tokens in one grouped pass (logits memory)")
    parser.add_argument('--max_steps', type=int, help="Stop after this many optimizer steps (-1 = epochs decide)", default=-1)
    parser.add_argument('--benchmark', type=int, help="Time N training steps (no val/ckpts) and project the full run", default=0)
    parser.add_argument('--usd_per_hour', type=float, help="GPU price for the --benchmark cost projection", default=0.0)
    parser.add_argument('--logger', type=str, choices=["wandb", "csv"], help="wandb or a local CSV log", default="csv")

    parser.add_argument('--validate_ckpt', type=str, default=None,
                        help="only run the training-time validation (teacher-forced, block-causal mask) on this checkpoint")
    return parser.parse_args()
