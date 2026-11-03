#!/usr/bin/env python3
import os
import torch
import faulthandler, sys
from pathlib import Path
try:
    from ds_dict_private import ds_paths
except ImportError:
    from ds_dict import ds_paths
from whisper_module import LoRAStreamedWhisper
import whisper_rt.streaming_model as streaming_model
streaming_model.SDPA = os.environ.get("WHISPER_SDPA", "1") == "1"  # fused attention in training (same math, verified)
# cross-attn k/v once per step, bf16 frozen weights, casts once (same math, see streaming_model.FAST)
import whisper_rt.model
streaming_model.FAST = whisper_rt.model.AUTOCAST_WEIGHTS = os.environ.get("WHISPER_FAST", "1") == "1"
from benchmark import StepTimer
from training_code.utils import Config, parse_cmdl
from pytorch_lightning.loggers import  CSVLogger, WandbLogger
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint, EarlyStopping
import time


class StepLog(Callback):
    """Plain log lines (progress bars redraw in place and are hard to tail): every N steps and after each validation.
    The last `probe` steps of each window are timed with a CUDA sync: data wait (batch end -> next batch start, i.e.
    the dataloader) vs compute (batch start -> synced batch end)."""
    def __init__(self, every=50, probe=10):
        self.every, self.probe, self.t = every, probe, None
        self.end = None
        self.wait = self.comp = 0.0
        self.n = 0

    def _probing(self, g):
        return g % self.every >= self.every - self.probe or g % self.every == 0

    def on_train_batch_start(self, trainer, *args):
        now = time.perf_counter()
        if self.end is not None:
            self.wait += now - self.end
            self.n += 1
        self.end, self.start = None, now

    def on_train_batch_end(self, trainer, *args):
        g = trainer.global_step
        if self._probing(g) and torch.cuda.is_available():
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.comp += now - self.start
            self.end = now  # only probed steps open a wait interval
        if g % self.every or not trainer.is_global_zero:
            return
        now, m = time.time(), trainer.callback_metrics
        rate = f"{(now - self.t) / self.every:.2f} s/step" if self.t else "-"
        self.t = now
        probe = ""
        if self.n:
            w, c = self.wait / self.n, self.comp / max(self.n, 1)
            probe = f" | data wait {w:.3f} s ({100 * w / (w + c):.1f}%), compute {c:.3f} s"
        self.wait = self.comp = 0.0
        self.n = 0
        f = lambda k: f"{m[k].item():.4g}" if k in m else "-"
        print(f"\n[{time.strftime('%FT%TZ', time.gmtime())}] step {g}/{trainer.estimated_stepping_batches} epoch {trainer.current_epoch} "
              f"loss {f('train/loss')} kd {f('train/kd')} lr {f('train/lr')} {rate}{probe}", flush=True)

    def on_validation_end(self, trainer, *args):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        m = trainer.callback_metrics
        print(f"\n[{time.strftime('%FT%TZ', time.gmtime())}] VAL step {trainer.global_step} " +
              " ".join(f"{k}={m[k].item():.4f}" for k in ("val/wer_epoch", "val/cer_epoch", "val/loss_epoch") if k in m), flush=True)

# faulthandler.enable()
# faulthandler.dump_traceback_later(900, repeat=False, file=sys.stderr)
# print("faulthandler enabled", flush=True)

SEED = 3407
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# DEVICE = "cpu" 
seed_everything(SEED, workers=True)
torch.set_float32_matmul_precision("high")


whisper_lrs: dict[str, float] = {'tiny': 1.5e-3, 'base': 1e-3, 'small': 5e-4, 'medium': 2.5e-4, 'large': 1.75e-4, 'large-v2': 2e-4}

project_names = {
    "lora": "LoRA_whisper_stream",
}

def train_model(log_output_dir, check_output_dir, model_name, train_set, val_set, train_name, project_name, cfg: Config) -> None:

    Path(log_output_dir).mkdir(parents=True, exist_ok=True)
    Path(check_output_dir).mkdir(parents=True, exist_ok=True)

    if cfg.logger == "wandb":
        logger = WandbLogger(save_dir=log_output_dir, name=train_name, project=project_names[project_name])
    else:
        logger = CSVLogger(save_dir=log_output_dir, name=train_name)

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{check_output_dir}/checkpoint",
        filename="checkpoint-{epoch:04d}",
        save_top_k=cfg.top_k, # Best model save,
        monitor="val/wer",
        every_n_epochs=1
    )

    # Frequent step checkpoints so a preempted/rebooted box loses minutes, not hours.
    # Written to a temp file and renamed by Lightning; last.ckpt is what --ckpt auto resumes.
    steps_ckpt_callback = ModelCheckpoint(
        dirpath=f"{check_output_dir}/steps_checkpoint",
        filename="steps-checkpoint-{step:09d}",
        save_top_k=2,
        monitor="step",
        mode="max",
        save_last=True,
        every_n_train_steps=cfg.ckpt_every_n_steps
    )

    callback_list = [checkpoint_callback, steps_ckpt_callback, LearningRateMonitor(logging_interval="step"), StepLog()]
    
    if cfg.early_stop:
        early_stop_callback = EarlyStopping(
            monitor="val/wer",
            min_delta=0.00,
            patience=2,
            mode="min",
        )
        callback_list.append(early_stop_callback)

    if cfg.benchmark:
        callback_list = [StepTimer(warmup=min(5, cfg.benchmark // 3), batch_size=cfg.batch_size, train_tsvs=train_set,
                                   epochs=cfg.num_train_epochs, usd_per_hour=cfg.usd_per_hour)]

    # Model mux
    if cfg.lora and cfg.streaming_train:
        model = LoRAStreamedWhisper(cfg, model_name, cfg.lang, train_set, val_set, rank=cfg.rank, enc_emb_gran=cfg.gran, enc_context=cfg.extra_gran_blocks, sim_stream=cfg.sim_stream)
    
    trainer = Trainer(
        accelerator=DEVICE,
        max_epochs=cfg.num_train_epochs,
        max_steps=cfg.benchmark or cfg.max_steps,
        log_every_n_steps=10,
        callbacks=callback_list,
        logger=logger if not (cfg.no_logger or cfg.benchmark) else False,
        enable_checkpointing=not cfg.benchmark,
        deterministic=True,
        num_sanity_val_steps=0 if cfg.benchmark else 1,
        strategy=cfg.strategy,
        fast_dev_run=cfg.fast_dev_run,
        precision=cfg.precision,
        val_check_interval=cfg.val_check_interval,
        limit_val_batches=0 if cfg.benchmark else cfg.limit_val_batches,
        # devices=8
        # precision="16"
        # accumulate_grad_batches=cfg.gradient_accumulation_steps,
    )

    if cfg.validate_ckpt:
        # Same val set, batches, mask and metrics as during training, nothing is written
        trainer = Trainer(accelerator=DEVICE, logger=False, enable_checkpointing=False, deterministic=True,
                          precision=cfg.precision, limit_val_batches=cfg.limit_val_batches)
        res = trainer.validate(model, ckpt_path=cfg.validate_ckpt)
        print("VALIDATE", cfg.validate_ckpt, {k: round(float(v), 5) for k, v in res[0].items()}, flush=True)
        return

    ckpt = None if cfg.benchmark else cfg.ckpt
    if ckpt == "auto":
        last = Path(check_output_dir) / "steps_checkpoint" / "last.ckpt"
        ckpt = str(last) if last.exists() else None
        print(f"resume: {ckpt or 'none, starting fresh'}")
        if not ckpt and os.environ.get("REQUIRE_RESUME"):
            raise SystemExit(f"REQUIRE_RESUME: no {last}, refusing to restart training from scratch")
    trainer.fit(model, ckpt_path=ckpt)


if __name__ == "__main__":

    project_name = None
    
    args = parse_cmdl()
    
    # Training config
    cfg = Config(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        adam_epsilon=args.adam_epsilon,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        num_worker=args.num_worker,
        num_train_epochs=args.epochs,
        gradient_accumulation_steps=args.gacc,
        no_logger=args.no_logger,
        dataset=args.dataset,
        name=args.name,
        top_k=args.top_k,
        sample_rate=16_000,
        ckpt=args.ckpt,
        size=args.size,
        lora=args.lora,
        lora_ckpt=args.lora_ckpt,
        rank=args.rank,
        mlp_rank=args.mlp_rank,
        lora_dropout=args.lora_dropout,
        distill_weight=args.distill_weight,
        distill_temp=args.distill_temp,
        gran=args.gran,
        extra_gran_blocks=args.extra_gran_blocks,
        sim_stream=args.simulate_stream,
        fast_dev_run=args.fast_dev_run,
        early_stop=args.early_stop,
        strategy=args.strategy,
        streaming_train=args.streaming_train,
        streaming_random=args.streaming_random,
        streaming_fraction=args.streaming_fraction,
        seed=SEED,
        multilingual=args.multilingual,
        custom_len=args.custom_len,
        use_from_ft_ckpt=args.use_from_ft_ckpt,
        lmdb=args.lmdb,
        self_supervision=args.self_supervision,
        slices_num=args.num_slices,
        random_masking=args.random_masking,
        lang=args.lang,
        shared_encoder=args.shared_encoder,
        grad_checkpointing=args.grad_checkpointing,
        grad_clip=args.grad_clip,
        precision=args.precision,
        out_dir=args.out_dir,
        ckpt_every_n_steps=args.ckpt_every_n_steps,
        val_check_interval=int(args.val_check_interval) if args.val_check_interval > 1 else args.val_check_interval,
        limit_val_batches=int(args.limit_val_batches) if args.limit_val_batches > 1 else args.limit_val_batches,
        max_steps=args.max_steps,
        benchmark=args.benchmark,
        usd_per_hour=args.usd_per_hour,
        validate_ckpt=args.validate_ckpt,
        lr_schedule=args.lr_schedule,
        min_lr_ratio=args.min_lr_ratio,
        slice_group=args.slice_group,
        slice_group_tokens=args.slice_group_tokens,
        bucket_batches=args.bucket_batches,
    )
    cfg.logger = args.logger

    if args.lmdb:
        # Set lmdb paths for datasets
        cfg.lmdb_paths = {key: ds_paths[key].get('train-lmdb', None) for key in args.dataset}
        print(f"Using LMDB paths: {cfg.lmdb_paths}")

    if cfg.streaming_train:
        assert cfg.sim_stream == cfg.streaming_train, "When running in full stream mode you must simulate streaming!"
        cfg.sim_stream = True

    lr_addition = f"_LR-{cfg.learning_rate}"
    effective_bsize = cfg.batch_size * cfg.gradient_accumulation_steps

    if cfg.random_masking:
        cfg.name += f"_random-masking{cfg.slices_num}"

    if cfg.lora and cfg.streaming_train:
        mlp_tag = f"-mlp{cfg.mlp_rank}" if cfg.mlp_rank else ""  # outside the f-string: Python < 3.12 can't nest same quotes
        kd_tag = f"_kd{cfg.distill_weight:g}" if cfg.distill_weight else ""
        dir_name = f"LoRA_streamed_whisper_{Path(cfg.size).stem}_{'-'.join(cfg.dataset)}_{effective_bsize}_{cfg.name}{lr_addition}_r{cfg.rank}{mlp_tag}{kd_tag}_g{cfg.gran}_eg{cfg.extra_gran_blocks}_top{cfg.top_k}_full-stream{cfg.streaming_train}_random-order{cfg.streaming_random}_fraction{cfg.streaming_fraction}"
        project_name = "lora"
    
    # Run trainer
    train_model(
        log_output_dir=os.path.join(cfg.out_dir, "logs", dir_name),
        check_output_dir=os.path.join(cfg.out_dir, "ckpts", dir_name),
        model_name=args.size,
        train_set=[ds_paths[key]['train'] for key in args.dataset],
        val_set=[ds_paths[key]['val'] for key in args.dataset],
        train_name=dir_name,
        project_name=project_name,
        cfg=cfg
    )

    
