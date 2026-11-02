import math
import json
import os
import sys
sys.path.append("./")
import torch
import random
import evaluate
import whisper_rt
import whisper_rt.tokenizer as whisper_tokenizer

from torch import nn, Tensor
import torch.nn.functional as F
from samplers import BucketBatchSampler
from torch.optim.adamw import AdamW
from training_code.utils import Config
from whisper_rt import StreamingWhisper
from whisper_rt.audio import HOP_LENGTH
from whisper_rt.normalizers import EnglishTextNormalizer


def whitespace_normalizer(text: str) -> str:
    # non-English: keep diacritics (tashkeel errors must count), only collapse spaces
    return " ".join(text.split())
from pytorch_lightning import LightningModule
from torch.optim.lr_scheduler import LambdaLR, LinearLR, ReduceLROnPlateau
from training_code.collators import WhisperDataCollatorWithPadding, LoRAWhisperDataCollatorWithPadding
from training_code.datasets_classes import TIMIT, WAVsDataset, AlignedTextGridDataset, AlignedTextGridDatasetLMDB

def cosine_warmup(warmup: int, total: int, floor: float):
    """LR multiplier: linear 0 -> 1 over `warmup` steps, then cosine 1 -> floor at `total`."""
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return f


class WhisperCustomModel(LightningModule):
    def __init__(self, cfg:Config, model_name="tiny", lang="en", train_dataset: str = None, eval_dataset: str = None, task="transcribe", load_offline_model: bool = True) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.task = task
            self.lang = lang
            if load_offline_model:
                self.model = whisper_rt.load_model(model_name)
                self._make_tokenizer()

            self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            self.metrics_wer = evaluate.load("wer")
            self.metrics_cer = evaluate.load("cer")

            self.params = self.model if load_offline_model else None

            self.cfg = cfg
            self.__train_dataset = train_dataset
            self.__eval_dataset = eval_dataset

    def _make_tokenizer(self):
        # num_languages from the model: large-v3/turbo have 100, the default 99 shifts every special token by one
        self.tokenizer: whisper_tokenizer = whisper_tokenizer.get_tokenizer(
            self.model.is_multilingual, num_languages=self.model.num_languages, language=self.lang, task=self.task
        )

    def forward(self, x):
        return self.model(x)

    def calc_wer_val(self, out: Tensor, labels: Tensor):
        out[out == -100] = self.tokenizer.eot
        labels[labels == -100] = self.tokenizer.eot

        o_list, l_list = [], []
        for o, l in zip(out, labels):
            o = torch.argmax(o, dim=1)
            o_list.append(self.normalizer(self.tokenizer.decode(o)))
            l_list.append(self.normalizer(self.tokenizer.decode(l)))
            
        wer = self.metrics_wer.compute(references=l_list, predictions=o_list)
        return wer

    def training_step(self, batch, batch_id):
        input_ids = batch["input_ids"]
        labels = batch["labels"].long()
        dec_input_ids = batch["dec_input_ids"].long()

        with torch.no_grad():
            audio_features = self.model.encoder(input_ids)

        out, _, _ = self.model.decoder(dec_input_ids, audio_features)

        loss = self.loss_fn(out.view(-1, out.size(-1)), labels.view(-1))
        self.log("train/loss", loss, on_step=True, prog_bar=True, logger=True)
        return loss

    def validation_step(self, batch, batch_id):
        input_ids = batch["input_ids"]
        labels = batch["labels"].long()
        dec_input_ids = batch["dec_input_ids"].long()

        audio_features = self.model.encoder(input_ids)
        out, _, _ = self.model.decoder(dec_input_ids, audio_features)

        loss = self.loss_fn(out.view(-1, out.size(-1)), labels.view(-1))
        wer = self.calc_wer_val(out, labels)

        self.log("val/loss", loss, on_step=True, prog_bar=True, logger=True, on_epoch=True)
        self.log("val/wer", wer, on_step=True, prog_bar=True, logger=True, on_epoch=True)

        return {
            "wer": wer,
            "loss": loss
        }

    def configure_optimizers(self):
        model = self.params
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters()
                            if not any(nd in n for nd in no_decay)],
                "weight_decay": self.cfg.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters()
                            if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters,
                        lr=self.cfg.learning_rate,
                        eps=self.cfg.adam_epsilon)
        self.optimizer = optimizer

        scheduler = LinearLR(
            self.optimizer, start_factor=0.5, end_factor=0.8, total_iters=self.t_total
        )

        self.scheduler = scheduler

        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            self.t_total = (
                (len(self.__train_dataset) // (self.cfg.batch_size))
                // self.cfg.gradient_accumulation_steps
                * float(self.cfg.num_train_epochs)
            )

    def get_dataset(self, ds_path: str, split: str):
        return TIMIT(ds_path, self.tokenizer)
        
    def train_dataloader(self):
        dataset = self.get_dataset(self.__train_dataset, "train")
        return torch.utils.data.DataLoader(dataset,
                        batch_size=self.cfg.batch_size,
                        drop_last=True, shuffle=True, num_workers=self.cfg.num_worker,
                        collate_fn=WhisperDataCollatorWithPadding()
                        )

    def val_dataloader(self):
        dataset = self.get_dataset(self.__eval_dataset, "val")
        return torch.utils.data.DataLoader(dataset,
                        batch_size=self.cfg.batch_size,
                        num_workers=self.cfg.num_worker,
                        collate_fn=WhisperDataCollatorWithPadding()
                        )
    

class LoRAStreamedWhisper(WhisperCustomModel):
    def __init__(self, cfg: Config, model_name="tiny", lang="en", train_dataset: str = None, eval_dataset: str = None, task="transcribe", rank=8, enc_emb_gran=15, enc_context=1, sim_stream=False, beam_size=None, use_kv_cache=False, use_ca_kv_cache=False, get_times=False, eval_script=False) -> None:
        super().__init__(cfg, model_name, lang, train_dataset, eval_dataset, task, load_offline_model=False)

        self.automatic_optimization = not cfg.streaming_train

        # if model_name != "large-v2" and not eval_script:
        print(f"enc_emb_gran: {enc_emb_gran}")
        if not cfg.use_from_ft_ckpt:
            self.model: StreamingWhisper = whisper_rt.load_streaming_model_for_train(model_name, 
                                                                                    advisor_ckpt_path=None,
                                                                                    advisor_type=None,
                                                                                    rank=rank,
                                                                                    gran=enc_emb_gran,
                                                                                    extra_gran_blocks=enc_context,
                                                                                    mlp_rank=cfg.mlp_rank,
                                                                                    )
        else:
            self.model: StreamingWhisper = whisper_rt.load_streaming_model(cfg.size, cfg.gran * 20)
        
        for n, p in self.model.named_parameters():
            if "lora" not in n:
                p.requires_grad = False
        whisper_rt.streaming_model.LoraLayer.dropout_p = cfg.lora_dropout
        if whisper_rt.streaming_model.FAST and str(cfg.precision).startswith("bf16"):
            print(f"bf16 frozen base: {whisper_rt.streaming_model.bf16_frozen_base(self.model)} tensors")

        self._make_tokenizer()
        self.normalizer = EnglishTextNormalizer() if lang == "en" else whitespace_normalizer
        if cfg.lora_ckpt:
            # start from a trained LoRA (e.g. step 24,900) with a fresh optimizer and schedule; --ckpt resumes instead
            lora = {k.removeprefix("model."): v for k, v in
                    torch.load(cfg.lora_ckpt, map_location="cpu", weights_only=False)["state_dict"].items()}
            own = self.model.state_dict()
            bad = [k for k in lora if k not in own or own[k].shape != lora[k].shape]
            if bad or not lora:
                raise KeyError(f"--lora_ckpt {cfg.lora_ckpt}: {len(lora)} keys, mismatched {bad[:3]}")
            self.model.load_state_dict(lora, strict=False)
            print(f"loaded {len(lora)} LoRA tensors from {cfg.lora_ckpt}")
        if cfg.slice_group > 1 and not (whisper_rt.streaming_model.SDPA and whisper_rt.streaming_model.FAST):
            raise ValueError("--slice_group needs WHISPER_SDPA=1 and WHISPER_FAST=1")
        self.model.encoder._use_mask(True)
        self.model.encoder.grad_checkpointing = cfg.grad_checkpointing
        # checkpoints hold only the LoRA weights (see on_save_checkpoint); the frozen base comes from --size
        self.strict_loading = False

        self.model_name = model_name
        self.rank = self.model.rank
        self.enc_emb_gran = self.model.gran
        self.enc_context = self.model.extra_gran_blocks
        self.simulate_stream = sim_stream
        self.full_stream = cfg.streaming_train
        self.beam_size = beam_size
        self.language = lang
        self.use_kv_cache = use_kv_cache
        self.use_ca_kv_cache = use_ca_kv_cache
        self.get_times = get_times
        self.eval_script = eval_script
        self.lmdb_paths = cfg.lmdb_paths

        # for stream mode train
        self.num_frames = self.model.dims.n_audio_ctx // self.enc_emb_gran # 1500 // enc_emb_gran
        self.mel_samples = self.enc_emb_gran * 2 * HOP_LENGTH

        self.params = None

        self.last_out = None
        self.__train_dataset = train_dataset
        self.__eval_dataset = eval_dataset

    def _decode_text(self, tokens: Tensor) -> str:
        # text tokens up to the first <|endoftext|>; drops -100 padding and the sot/lang/task prefix
        ids = []
        for t in tokens.tolist():
            if t == self.tokenizer.eot:
                break
            if 0 <= t < self.tokenizer.eot:
                ids.append(t)
        return self.normalizer(self.tokenizer.decode(ids))

    def _calc_labels(self, labels: Tensor, endpoints: Tensor, index: int, out: Tensor = None):
        if self.cfg.self_supervision and out is not None:
            # get predicted tokens
            pred_tokens = torch.argmax(out, dim=-1)

            # find first eot in predictions
            eot_mask = (pred_tokens == self.tokenizer.eot)
            eot_indices = eot_mask.int().argmax(dim=-1)

            # create new labels
            clone_labels = labels.clone()

            for i in range(labels.shape[0]):
                eot_idx = eot_indices[i].item()
                if eot_idx < labels.shape[1]:
                    clone_labels[i, :eot_idx + 1] = pred_tokens[i, :eot_idx + 1]
                    clone_labels[i, eot_idx] = self.tokenizer.eot
                    clone_labels[i, eot_idx + 1:] = -100
                else:
                    # no eot found, use all predictions
                    clone_labels[i, :] = pred_tokens[i, :]
            
            return clone_labels
            
        else:
            if not self.cfg.random_masking:
                t_seconds = (index + 1) * self.enc_emb_gran * 0.02
            else:
                t_seconds = index * 0.02
            
            # take only relevant labels into account
            mask = (endpoints <= t_seconds) & (endpoints != -100)
            eot_indices = mask.int().argmin(dim=-1)
            
            clone_labels = labels.clone()
            
            # ignore irrelevant labels
            clone_labels.masked_fill_(~mask, -100)  # no boolean-index nonzero() -> no GPU sync per slice

            # mark eot labels
            clone_labels[torch.arange(labels.shape[0], device=labels.device), eot_indices] = self.tokenizer.eot
            return clone_labels

    def _get_sample_points(self, endpoints: Tensor):
        # base case
        if self.cfg.streaming_fraction == 1:
            return range(self.enc_context, self.num_frames)

        biggest_endpoint = endpoints.max().item()

        # determine last index.
        num_frames = min(int(((biggest_endpoint / 0.02) // self.enc_emb_gran) + int(1 / (self.enc_emb_gran * 0.02)) + 1), self.num_frames) # adding 1 sec of silence
        new_range = range(self.enc_context, num_frames)

        sample_points = random.sample(new_range, k=int(len(new_range) * self.cfg.streaming_fraction) + 1)

        if self.cfg.streaming_random:
            return sample_points

        return sorted(sample_points)

    def _get_sample_points_random_mask(self, endpoints: Tensor):
        biggest_endpoint = endpoints.max().item()
        ls_choices = list(range(5, 55, 5))
        ls_weights = [15, 20, 25, 20, 15, 1, 1, 1, 1, 1]
        lengths = [30]
        curr_sum = 30
        last_index = biggest_endpoint // 0.02

        while curr_sum < last_index:
            l = random.choices(ls_choices, weights=ls_weights, k=1)[0]
            
            if curr_sum + l > last_index:
                l = (int(last_index - curr_sum) // 5) * 5
                lengths.append(l)
                break

            lengths.append(l)
            curr_sum += l
        
        sample_points = [sum(lengths[:i]) for i in range(1, len(lengths) + 1)]
        mask = torch.full((sample_points[-1], sample_points[-1]), float("-inf"))
        start = 0
        for l in lengths:
            end = start + l
            mask[start:end, :end] = 0
            start = end
        

        # Now sample self.cfg.slices_num points from sample_points, if there are less, return all.
        if len(sample_points) <= self.cfg.slices_num:
            sample_points = sorted(sample_points)
        else:
            sample_points = sorted(random.sample(sample_points, k=self.cfg.slices_num))

        return sample_points, mask

    def _forward_step_stream(self, batch, step):
        input_ids = batch["input_ids"]
        labels = batch["labels"].long()
        dec_input_ids = batch["dec_input_ids"].long()
        endpoints = batch["endpoints"]

        if step == "train":
            optimizer = self.optimizers()

        # forward
        if self.cfg.random_masking:
            sample_points, mask_value = self._get_sample_points_random_mask(endpoints)
            mask_value = mask_value.to(input_ids.device)
        else:
            sample_points = self._get_sample_points(endpoints)

        for i in sample_points:
            if self.cfg.random_masking:
                audio_features = self.model.encoder(input_ids[..., :i * 2], index=[0, i], mask=mask_value)
            else:
                audio_features = self.model.encoder(input_ids[..., :(i + 1) * (self.enc_emb_gran * 2)], index=[0, (i + 1) * self.enc_emb_gran], mask=True)
            out = self.model.decoder(dec_input_ids, audio_features, dump_type="None")

            if step == "train":
                optimizer.zero_grad()

            # loss calc
            frame_labels = self._calc_labels(labels, endpoints, i, out if self.cfg.self_supervision else None)
            loss = self.loss_fn(out.view(-1, out.size(-1)), frame_labels.view(-1))

            # optimizer step if relevant.
            if step == "train":
                loss.backward()
                optimizer.step() # might move optimizer step to out of the loop for faster training

        if step == "train":
            return loss
        
        return out, loss

    def _forward_step_stream_shared(self, batch, step):
        """Random-mask streaming step with one encoder pass. Under the block-causal
        mask, frames before a block boundary never attend past it, so the full
        pass's features[:, :i] equal a pass over the prefix ending at i (up to the
        conv frontend's one-mel-frame lookahead at the cut). Upstream re-runs the
        whole encoder per slice and steps the optimizer per slice; here the slice
        losses are averaged into one step: ~num_slices x less encoder compute."""
        input_ids = batch["input_ids"]
        labels = batch["labels"].long()
        dec_input_ids = batch["dec_input_ids"].long()
        endpoints = batch["endpoints"]

        train = step == "train"
        teacher = self._teacher_logprobs(batch["teacher_input_ids"], dec_input_ids) if train and self.cfg.distill_weight else None

        sample_points, mask_value = self._get_sample_points_random_mask(endpoints)
        mask_value = mask_value.to(input_ids.device)
        last = sample_points[-1]
        audio_features = self.model.encoder(input_ids[..., :last * 2], index=[0, last], mask=mask_value)

        # Backward each slice's decoder pass right away (its vocab-sized logits are the memory hog:
        # 30 slices x batch x tokens x 51,866 held at once OOMed a 24 GB card), collecting the
        # gradient on a detached copy of the encoder output, then push that through the encoder once.
        # Same gradients as backward on the mean loss.
        if train:
            optimizer = self.optimizers()
            optimizer.zero_grad()
        feats = audio_features.detach().requires_grad_(train)
        # cross-attention k/v projected once over the whole clip and sliced per prefix (same values: the projections
        # act per frame); gradients collect on fp32 detached copies like feats and go back through once after the loop
        kv = self.model.decoder.cross_kv(feats) if whisper_rt.streaming_model.FAST else None
        kv_d = [tuple(t.detach().float().requires_grad_(train) for t in p) for p in kv] if kv else None
        loss = torch.zeros((), device=input_ids.device)
        kd_total = torch.zeros((), device=input_ids.device)
        if self.cfg.slice_group > 1:
            loss, kd_total = self._grouped_slices(dec_input_ids, labels, endpoints, kv_d, teacher, sample_points, train)
        for i in sample_points if self.cfg.slice_group <= 1 else ():
            xa = [(k[:, :i], v[:, :i]) for k, v in kv_d] if kv else feats[:, :i]
            out = self.model.decoder(dec_input_ids, xa, dump_type="None")
            frame_labels = self._calc_labels(labels, endpoints, i)
            slice_loss = self.loss_fn(out.view(-1, out.size(-1)), frame_labels.view(-1)) / len(sample_points)
            if teacher is not None:
                # only tokens whose audio the student has heard; the forced eot has no teacher counterpart.
                # Masked mean instead of out[heard] / heard.any(): those sync GPU->CPU 3x per slice and
                # left the GPU idle while the CPU caught up (~30% util dips). Same value as batchmean on out[heard].
                heard = ((frame_labels == labels) & (frame_labels != -100)).float()
                T = self.cfg.distill_temp
                kl_tok = F.kl_div(F.log_softmax(out.float() / T, -1), teacher, log_target=True, reduction="none").sum(-1)
                kd = (kl_tok * heard).sum() / heard.sum().clamp(min=1) * T * T
                slice_loss = slice_loss + self.cfg.distill_weight * kd / len(sample_points)
                kd_total = kd_total + kd.detach() / len(sample_points)
            if train:
                self.manual_backward(slice_loss)
            loss = loss + slice_loss.detach()
            del out

        if train:
            if kv:
                torch.autograd.backward([t for p in kv for t in p], [d.grad.to(t.dtype) for p, pd in zip(kv, kv_d) for t, d in zip(p, pd)])
            audio_features.backward(feats.grad)
            if self.cfg.grad_clip:
                self.clip_gradients(optimizer, gradient_clip_val=self.cfg.grad_clip, gradient_clip_algorithm="norm")
            optimizer.step()
            self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True, logger=True)
            if teacher is not None:
                self.log("train/kd", kd_total, on_step=True, logger=True)
            if self.cfg.lr_schedule == "cosine":
                self.lr_schedulers().step()
        return loss

    def _grouped_slices(self, dec_input_ids, labels, endpoints, kv_d, teacher, sample_points, train):
        """The slice loop as fewer, wider decoder passes: each pass stacks up to --slice_group prefixes along the batch,
        with a mask instead of a shorter k/v, so same losses and gradients with far fewer GPU kernels to launch (each
        launch costs CPU on one core, which is what limits training). --slice_group_tokens caps a pass's logits memory."""
        B, T = dec_input_ids.shape
        S = len(sample_points)
        g = max(1, min(self.cfg.slice_group, self.cfg.slice_group_tokens // (B * T)))
        device = dec_input_ids.device
        loss = torch.zeros((), device=device)
        kd_total = torch.zeros((), device=device)
        for n in range(0, S, g):
            points = sample_points[n:n + g]  # sorted, so the pass pads to its own longest prefix only
            G, L = len(points), points[-1]
            ends = torch.tensor(points, device=device).repeat_interleave(B)
            heard_audio = (torch.arange(L, device=device) < ends[:, None])[:, None, None]
            xa = [(k[:, :L].repeat(G, 1, 1), v[:, :L].repeat(G, 1, 1), heard_audio) for k, v in kv_d]
            out = self.model.decoder(dec_input_ids.repeat(G, 1), xa, dump_type="None").view(G, B, T, -1)
            frame_labels = torch.stack([self._calc_labels(labels, endpoints, i) for i in points])
            ce = F.cross_entropy(out.view(-1, out.size(-1)), frame_labels.view(-1), ignore_index=-100, reduction="none")
            # per-slice means, like loss_fn on each slice: slices with few heard tokens keep their full weight
            group_loss = (ce.view(G, B, T).sum((1, 2)) / (frame_labels != -100).sum((1, 2))).sum() / S
            if teacher is not None:
                heard = ((frame_labels == labels) & (frame_labels != -100)).float()
                tau = self.cfg.distill_temp
                kl_tok = F.kl_div(F.log_softmax(out.float() / tau, -1), teacher.expand(G, -1, -1, -1), log_target=True, reduction="none").sum(-1)
                kd = (kl_tok * heard).sum((1, 2)) / heard.sum((1, 2)).clamp(min=1) * tau * tau
                group_loss = group_loss + self.cfg.distill_weight * kd.sum() / S
                kd_total = kd_total + kd.detach().sum() / S
            if train:
                self.manual_backward(group_loss)
            loss = loss + group_loss.detach()
            del out, ce
        return loss, kd_total

    @torch.no_grad()
    def _teacher_logprobs(self, mel: Tensor, dec_input_ids: Tensor) -> Tensor:
        """The frozen base model (LoRA off, full attention) on the whole clip, teacher-forced on the labels."""
        self.model._turn_off_lora()
        try:
            out = self.model.decoder(dec_input_ids, self.model.encoder._no_mask_forward(mel), dump_type="None")
        finally:
            self.model._turn_on_lora()
        return F.log_softmax(out.float() / self.cfg.distill_temp, -1)

    def _forward_step(self, batch, step):
        input_ids = batch["input_ids"]
        labels = batch["labels"].long()
        dec_input_ids = batch["dec_input_ids"].long()

        # self.model.encoder.reset()
        audio_features = self.model.encoder(input_ids, mask=True) # use mask for fast learning, simulates stream mode
        out = self.model.decoder(dec_input_ids, audio_features, dump_type="None")

        # loss calc
        loss = self.loss_fn(out.view(-1, out.size(-1)), labels.view(-1))

        if step == "train":
            return loss
        
        return out, loss

    def training_step(self, batch, batch_id):
        if self.full_stream and self.cfg.shared_encoder and self.cfg.random_masking:
            loss = self._forward_step_stream_shared(batch, "train")
        elif self.full_stream:
            loss = self._forward_step_stream(batch, "train")
        else:
            loss = self._forward_step(batch, "train")

        self.log("train/loss", loss, on_step=True, prog_bar=True, logger=True, sync_dist=True)

        return loss

    def validation_step(self, batch, batch_id):
        out, loss = self._forward_step(batch, "val")
        pred_ids = torch.argmax(out, dim=-1)
        preds = [self._decode_text(o) for o in pred_ids]
        refs = [self._decode_text(l) for l in batch["labels"]]
        wer = self.metrics_wer.compute(references=refs, predictions=preds)
        cer = self.metrics_cer.compute(references=refs, predictions=preds)
        # preds above run to the first predicted <|endoftext|>: one missed EOT pulls in argmax junk
        # from padded positions the loss never trains. Masked = cut at the reference length.
        masked = torch.where(batch["labels"] == -100, torch.full_like(pred_ids, self.tokenizer.eot), pred_ids)
        preds_m = [self._decode_text(o) for o in masked]
        self.log("val/cer_masked", self.metrics_cer.compute(references=refs, predictions=preds_m), logger=True, sync_dist=True)
        self.log("val/wer_masked", self.metrics_wer.compute(references=refs, predictions=preds_m), logger=True, sync_dist=True)
        # positionwise: the teacher-forced prediction at every reference position, EOTs skipped instead of
        # ending the text. A premature EOT on a long ayah no longer turns the whole clip into deletions.
        lab = batch["labels"]
        preds_pw = [self.normalizer(self.tokenizer.decode([t for t, l in zip(p.tolist(), y.tolist())
                                                           if l != -100 and 0 <= t < self.tokenizer.eot]))
                    for p, y in zip(pred_ids, lab)]
        self.log("val/cer_pw", self.metrics_cer.compute(references=refs, predictions=preds_pw), logger=True, sync_dist=True)
        self.log("val/wer_pw", self.metrics_wer.compute(references=refs, predictions=preds_pw), logger=True, sync_dist=True)
        self.log("val/eot_early", float(sum(len(p) < len(q) for p, q in zip(preds, preds_pw))), logger=True, sync_dist=True, reduce_fx="sum")
        if os.environ.get("VAL_DUMP"):  # per-clip predictions, one JSON line per clip
            with open(os.environ["VAL_DUMP"], "a", encoding="utf-8") as f:
                for b, (r, p, q) in enumerate(zip(refs, preds, preds_pw)):
                    f.write(json.dumps({"batch": batch_id, "i": b, "ref": r, "pred": p, "pred_pw": q,
                                        "cer": self.metrics_cer.compute(references=[r], predictions=[p]) if r else None},
                                       ensure_ascii=False) + "\n")
        self.log("val/eot_missed", float(sum(len(p) > len(m) for p, m in zip(preds, preds_m))), logger=True, sync_dist=True, reduce_fx="sum")

        self.log("val/loss", loss, on_step=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val/wer", wer, on_step=True, prog_bar=True, logger=True, sync_dist=True)
        self.log("val/cer", cer, on_step=True, prog_bar=True, logger=True, sync_dist=True)

        return {
            "wer": wer,
            "loss": loss
        }

    def predict_step(self, batch, batch_id):
        wavs = batch["wav_path"]
        text = batch["text"]

        results, times = self.model.transcribe(wav_file=wavs[0],
                                            simulate_stream=True,
                                            beam_size=self.beam_size,
                                            language=self.language,
                                            use_ca_kv_cache=self.use_ca_kv_cache,
                                            use_sa_kv_cache=self.use_kv_cache,
                                            get_times=self.get_times)

        return [res.text for res in results], text, wavs[0], times

    def on_train_epoch_start(self):
        random.seed(self.current_epoch + self.cfg.seed)

    def on_train_epoch_end(self):
        if self.cfg.lr_schedule != "plateau":
            return
        model_sched = self.lr_schedulers()
        metrics = self.trainer.callback_metrics
        val_loss = metrics.get("val/loss", metrics.get("val/loss_epoch"))
        if val_loss is not None:  # absent when max_steps ends the run before a validation pass
            model_sched.step(val_loss)

    def get_dataset(self, ds_path, split):
        print(f"Stream simulation mode: {self.simulate_stream}")
        
        if self.full_stream and not self.cfg.self_supervision:
            return AlignedTextGridDatasetLMDB(ds_path=ds_path, lmdb_paths=self.lmdb_paths, tokenizer=self.tokenizer, get_streamed_mel=True, gran=self.enc_emb_gran, extra_gran_blocks=self.enc_context, n_mels=self.model.dims.n_mels, multilingual=self.cfg.multilingual,
                                               teacher_mel=bool(self.cfg.distill_weight) and split == "train")
        
        return WAVsDataset(ds_path=ds_path, tokenizer=self.tokenizer, get_streamed_mel=self.simulate_stream)
    
    def configure_optimizers(self):
        model = self.model
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if p.requires_grad],
                "weight_decay": self.cfg.weight_decay,
                "lr": self.cfg.learning_rate
            },
            {
                "params": [p for n, p in model.named_parameters() if not p.requires_grad],
                "weight_decay": 0.0,
                "lr": 0
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters,
                        eps=self.cfg.adam_epsilon)
        self.optimizer = optimizer

        if self.cfg.lr_schedule == "cosine":
            # stepped by hand after each optimizer step (manual optimization in streaming training)
            self.scheduler = LambdaLR(self.optimizer, cosine_warmup(self.cfg.warmup_steps,
                                                                    int(self.trainer.estimated_stepping_batches),
                                                                    self.cfg.min_lr_ratio))
            return [optimizer], [{"scheduler": self.scheduler, "interval": "step"}]

        scheduler = ReduceLROnPlateau(
            self.optimizer, 'min', patience=2, factor=0.5
        )

        self.scheduler = scheduler

        return [optimizer], [{"scheduler": scheduler, "monitor": "val/loss"}]
    
    def train_dataloader(self):
        dataset = self.get_dataset(self.__train_dataset, "train")
        if self.cfg.bucket_batches:
            dur = dataset.ds_df["duration"].astype(float).tolist()
            # one optimizer step per batch: the checkpoint's global_step = batches done (trainer.global_step
            # still reads 0 when the first epoch's iterator is built, so on_load_checkpoint records it)
            sampler = BucketBatchSampler(dur, self.cfg.batch_size, self.cfg.seed,
                                         start_step=lambda: getattr(self, "_resume_step", 0))
            return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=self.cfg.num_worker,
                                               pin_memory=True, collate_fn=LoRAWhisperDataCollatorWithPadding())
        return torch.utils.data.DataLoader(dataset,
                        batch_size=self.cfg.batch_size,
                        drop_last=True, shuffle=True, num_workers=self.cfg.num_worker, pin_memory=True,
                        collate_fn=LoRAWhisperDataCollatorWithPadding())

    def val_dataloader(self):
        dataset = self.get_dataset(self.__eval_dataset, "val")
        return torch.utils.data.DataLoader(dataset,
                        batch_size=self.cfg.batch_size,
                        num_workers=self.cfg.num_worker, pin_memory=True,
                        collate_fn=LoRAWhisperDataCollatorWithPadding())

    def on_load_checkpoint(self, checkpoint):
        self._resume_step = int(checkpoint.get("global_step", 0))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["dims"] = self.model.dims.__dict__
        # base weights are frozen and reloaded from --size: keep checkpoints ~LoRA-sized (MBs, not 3 GB)
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if "lora" in k}
        checkpoint["cfg"] = {"gran": self.enc_emb_gran, "rank": self.rank, "mlp_rank": self.model.mlp_rank, "extra_gran_blocks": self.enc_context,
                             "base_model": self.model_name, "random_masking": self.cfg.random_masking, "lang": self.lang}
