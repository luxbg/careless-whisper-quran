# Report 01: Data and word alignment

## Source

[EveryAyah](https://huggingface.co/datasets/tarteel-ai/everyayah) (`tarteel-ai/everyayah`) contains one recording
per ayah for each of 36 reciter collections, 16 kHz mono PCM, with the ayah text in the Tanzil "simple" orthography,
diacritics included. The training split holds 187,785 clips (829 hours, mean 15.9 s). The dataset's own train,
validation and test splits were kept unchanged.

The source audio was verified to reach the model untouched: for five sampled clips, the original WAV bytes in the
dataset and the prepared FLAC files decode to identical samples. Preparation stores audio losslessly and does not
resample, because the source is already 16 kHz mono.

## Selection

| Split | Candidates | Kept | Skipped | Hours kept |
|---|---|---|---|---|
| Train | 167,908 (all clips up to 30 s) | 156,075 | 11,833 (7.0%) | 561 |
| Validation | 2,098 (every 10th clip, up to 30 s) | 1,932 | 166 | 7 |
| Test | 2,110 (every 10th clip, up to 30 s) | 1,963 | 147 | 7 |

Clips longer than 30 s were dropped, as in the original Quran fine-tune, because a Whisper window is 30 s; this removes
about 10% of the clips but a larger share of the hours, since they are the longest ayat. Validation and test were
subsampled tenfold to keep evaluation affordable. A clip was skipped when its text could not be matched to an ayah,
when forced alignment failed, or when the alignment's mean log-probability per frame was below −1.0.

## Why word timings are needed

Streaming training pairs each prefix of the audio with the words already spoken in it. EveryAyah has no timing
information, so word boundaries were computed by forced alignment.

## Aligner

A FastConformer CTC model trained on Quranic recitation (`Muno459/fastconformer-quran`, ONNX export, full context),
copied in `extras/fastconformer-quran-onnx/`. Features: 80-bin log-mel (librosa-style filters), 10 ms hop,
per-utterance normalization; the model emits one frame per 80 ms. Alignment uses Viterbi decoding over the CTC
trellis of the reference tokens.

Three details mattered:

1. Spelling. The aligner was trained on the assimilated orthography (`quran-simple-assimilated`), while
   EveryAyah uses "simple". Each clip is matched to its ayah by comparing bare letters and then aligned using the
   assimilated text of that ayah. 99.95% of clips up to 30 s matched with identical word counts; the rest were
   skipped. Word timings are mapped back to the "simple" words one to one.
2. Diacritic order. Tanzil writes a short vowel before shadda; the aligner's tokenizer expects shadda first and
   otherwise produces an orphan diacritic token that never aligns to a frame. Vowel and shadda are reordered before
   tokenization.
3. The last word. On every clip inspected, the aligner emits the final token on the very last frame, even after
   seconds of silence. Taking that as the end of the last word would teach the streaming model to wait. The last
   word's end is instead set to the last 80 ms frame whose energy is above 10% of the clip's peak RMS; the gap before
   that point is usually a madd held at the waqf.

A word's end is defined as the end of its last emitted token, not the start of the next word, so the pause after a
word is not counted as part of it.

## Output format

Each clip becomes a 16 kHz FLAC, a `.wrd` file with one `start end word` line per word (in samples), and a row in a
manifest TSV (`wav_path, tg_path, raw_text, reciter, duration, align_score`). Preparation is resumable per parquet
shard. On the RTX 4090 box the full training split took 24 minutes, its shards already downloaded during the pilot.

The prepared data is stored in the private dataset repository
[`Luxbg/quran-everyayah-aligned`](https://huggingface.co/datasets/Luxbg/quran-everyayah-aligned): one tar archive
per training reciter, one each for validation and test, and the manifests. The manifests contain absolute paths
from the training machine (`/workspace/careless-whisper-quran/prepared/...`); rewrite the prefix after extracting.

## Data issues found later

- Reciter restarts. Some recordings contain a phrase twice because the reciter stopped and restarted. The text
  does not, so those clips' word timings were aligned to text without the repeat. Roughly 2% of clips are affected,
  estimated from the test sample.
- Recording quality. Several reciters' source audio is strongly band-limited. Two Menshawi clips in the validation
  set have no measurable energy above 4 kHz and 99.5% of their energy below 2.7 kHz, which removes many of the cues that
  separate letters such as ث/ت and ذ/ز. These clips account for several of the worst validation results (see
  [report 04](04-validation-analysis.md)). everyayah.com publishes several bitrates for many reciters, so better sources may exist for some of them.
- Shared reciters. EveryAyah's splits share reciters, so the test set measures accuracy on familiar voices.
