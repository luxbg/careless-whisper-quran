"""Word timings for EveryAyah clips by CTC forced alignment with the offline
FastConformer-Quran ONNX model (Muno459/fastconformer-quran, full context).

Feature extraction, tashkeel reordering and the Viterbi aligner follow
~/Work/tarteel/live_transcribe_onnx_fastconformer_quran.py and gop_score.py,
which were validated against this model. One change: the aligner reports each
token's non-blank frames, not "until the next token starts", so a word's end is
where its last letter was heard, not the start of the next word (which would
fold the pause after it into the word and teach the streaming model to wait).

Model dir needs model.onnx, tokens.txt, tokenizer.model (gated on HF; copied
from ~/Work/tarteel/onnx-fastconformer-quran).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import sentencepiece as spm

SAMPLE_RATE = 16_000
BLANK_ID = 1024
FRAME_S = 0.080  # 10 ms hop, 8x subsampling

_VOWEL_MARKS = "ًٌٍَُِ"
_SHADDA = "ّ"


def normalize_tashkeel_order(text: str) -> str:
    """VOWEL+SHADDA -> SHADDA+VOWEL: the tokenizer fuses shadda-then-vowel into
    one piece; Tanzil writes vowel-then-shadda, which splits into an orphan
    diacritic token that never lines up with a frame."""
    out, i = [], 0
    while i < len(text):
        if i + 1 < len(text) and text[i] in _VOWEL_MARKS and text[i + 1] == _SHADDA:
            out += [_SHADDA, text[i]]
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def fbank_features(audio: np.ndarray) -> np.ndarray:
    """(80, T) per-utterance-normalized log-mel, as the offline model expects."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.remove_dc_offset = False
    opts.frame_opts.window_type = "hann"
    opts.mel_opts.low_freq = 0
    opts.mel_opts.num_bins = 80
    opts.mel_opts.is_librosa = True
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(SAMPLE_RATE, audio.astype(np.float32))
    fbank.input_finished()
    feats = np.stack([np.array(fbank.get_frame(i)) for i in range(fbank.num_frames_ready)])
    feats = (feats - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-5)
    return feats.T.astype(np.float32)


def ctc_token_spans(logprobs: np.ndarray, token_ids: Sequence[int], blank_id: int = BLANK_ID, frame_scores=False):
    """Viterbi forced alignment. Returns (spans, score): spans[i] = (first, last+1)
    frame where token i is emitted (non-blank), score = mean log-prob along the path.
    frame_scores=True: also returns the path's log-prob at every frame (for per-ayah scores)."""
    T = logprobs.shape[0]
    seq = [blank_id]
    for t in token_ids:
        seq += [int(t), blank_id]
    S = len(seq)
    if T < len(token_ids):
        raise ValueError(f"audio too short: {T} frames for {len(token_ids)} tokens")

    NEG_INF = -1e18
    seq_arr = np.asarray(seq, dtype=np.int64)
    emit = logprobs[:, seq_arr]
    alpha = np.full((T, S), NEG_INF)
    back = np.zeros((T, S), dtype=np.int8)
    alpha[0, 0] = emit[0, 0]
    alpha[0, 1] = emit[0, 1]
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[2:] = (seq_arr[2:] != blank_id) & (seq_arr[2:] != seq_arr[:-2])

    for t in range(1, T):
        if T > 20000 and t % (T // 10) == 0:
            print(f"aligning {10 * t // T * 10}%", flush=True)  # long surahs: progress for the dashboard
        prev = alpha[t - 1]
        c1 = np.concatenate([[NEG_INF], prev[:-1]])
        c2 = np.concatenate([[NEG_INF, NEG_INF], np.where(skip_ok[2:], prev[:-2], NEG_INF)])
        stacked = np.stack([prev, c1, c2])
        best = stacked.argmax(axis=0)
        alpha[t] = stacked[best, np.arange(S)] + emit[t]
        back[t] = -best

    s = S - 1 if alpha[T - 1, S - 1] >= alpha[T - 1, S - 2] else S - 2
    score = alpha[T - 1, s] / T
    path = [s]
    for t in range(T - 1, 0, -1):
        s = s + int(back[t, s])
        path.append(s)
    path.reverse()

    spans: List[Optional[list]] = [None] * len(token_ids)
    for t, s in enumerate(path):
        if seq[s] == blank_id:
            continue
        k = (s - 1) // 2
        if spans[k] is None:
            spans[k] = [t, t + 1]
        else:
            spans[k][1] = t + 1
    if any(sp is None for sp in spans):
        raise ValueError("a token got no frame")
    if frame_scores:
        return [tuple(sp) for sp in spans], float(score), emit[np.arange(T), np.asarray(path)]
    return [tuple(sp) for sp in spans], float(score)


@dataclass
class WordSpan:
    start_s: float
    end_s: float


class FastConformerAligner:
    def __init__(self, model_dir: Path, device: str = "cpu", threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        if device == "cuda":
            # Load torch's CUDA/cuDNN libs into the process first: on Vast's pytorch images they live in
            # the image's site-packages, where onnxruntime's own search (and preload_dlls) can't see them.
            import torch
            torch.zeros(1, device="cuda")
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
        self.session = ort.InferenceSession(str(Path(model_dir) / "model.onnx"), sess_options=opts, providers=providers)
        if device == "cuda" and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(f"onnxruntime fell back to {self.session.get_providers()}; check onnxruntime-gpu/CUDA libs")
        self.sp = spm.SentencePieceProcessor(model_file=str(Path(model_dir) / "tokenizer.model"))

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        x = fbank_features(audio)[None]
        length = np.array([x.shape[2]], dtype=np.int64)
        return self.session.run(["logprobs"], {"audio_signal": x, "length": length})[0][0]

    def transcribe(self, audio: np.ndarray) -> str:
        """Greedy CTC transcript (assimilated spelling). Independent of Whisper: used to check whether
        the audio really contains a repeat before scoring forgives one."""
        ids = self.log_probs(audio).argmax(axis=-1)
        keep = [int(t) for k, t in enumerate(ids) if t != BLANK_ID and (k == 0 or t != ids[k - 1])]
        return self.sp.decode(keep)

    def word_spans(self, audio: np.ndarray, text: str):
        """One WordSpan per whitespace word of `text` (assimilated spelling), plus
        the path score. Word end = end of its last emitted token."""
        logprobs = self.log_probs(audio)
        # dagger alef (U+0670) is not in the vocab: it encoded as <unk>, a token the model never emits,
        # which cost every word with it (الرَّحْمَٰنِ, ذَٰلِكَ...) a misplaced frame and ~0.8 of path score
        token_ids = self.sp.encode(normalize_tashkeel_order(text.replace("\u0670", "")), out_type=int)
        if self.sp.unk_id() in token_ids:
            raise ValueError(f"<unk> token in alignment text: {text!r}")
        pieces = [self.sp.id_to_piece(i) for i in token_ids]
        spans, score = ctc_token_spans(logprobs, token_ids)

        words: List[List[int]] = []
        for k, piece in enumerate(pieces):
            if piece.startswith("▁") or not words:
                words.append([k])
            else:
                words[-1].append(k)
        if len(words) != len(text.split()):
            raise ValueError(f"{len(words)} token words for {len(text.split())} text words")

        # The model always emits a clip's final token on the very last frame,
        # even after seconds of silence (seen on every clip checked). End the
        # last word where the audio goes quiet instead; the gap before that is
        # usually a madd held at the waqf, so the token before is too early.
        if len(spans) > 1:
            spans[-1] = (spans[-2][1], max(spans[-2][1] + 1, min(len(logprobs), speech_end_frame(audio))))
        out = [WordSpan(spans[ks[0]][0] * FRAME_S, spans[ks[-1]][1] * FRAME_S) for ks in words]
        return out, score


def speech_end_frame(audio: np.ndarray, rel_threshold: float = 0.1) -> int:
    """Index after the last 80 ms frame whose RMS is above rel_threshold * max."""
    hop = int(FRAME_S * SAMPLE_RATE)
    n = len(audio) // hop
    if n == 0:
        return 0
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1))
    loud = np.nonzero(rms > rel_threshold * rms.max())[0]
    return int(loud[-1]) + 1 if len(loud) else n
