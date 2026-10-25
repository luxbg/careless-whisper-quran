# Report 03: Streaming decoding and evaluation

## The evaluation loop

Each test clip is fed to the model chunk by chunk, exactly as a live microphone would deliver it: the log-mel
spectrogram is computed incrementally, the encoder processes the new frames against its cache, and the decoder
updates the transcript. The transcript after every chunk is recorded with the audio time and the compute time. At
the end of a clip one extra chunk of silence is fed, never past the 30-second window. Unless noted, results use 300
test clips drawn with a fixed seed.

Metrics are defined in the model card: CER and WER with diacritics kept, the restart-tolerant variants, commit lag
from the aligned end of each word, and the count of words never committed.

## The decoder

Greedy decoding with a stability rule. After a new chunk, the decoder recomputes its predictions for the tokens it
already emitted. Looking back over the last *k* tokens, a token stays if its probability did not drop since the
previous chunk, or if it is still the most likely token; at the first token that fails, it and everything after it
are removed. The decoder then appends new tokens, at most *n* per chunk, until it predicts end of text.

## What went wrong in the pilot, and the fixes

The pilot model's first streaming evaluation, with the decoder's original settings (*k* = 2, no limit on *n*):

| Chunk | CER | WER | Lag median / p90 | Never committed |
|---|---|---|---|---|
| 300 ms | 9.26% | 23.32% | 0.12 / 0.38 s | 952 of 3,075 words |
| 600 ms | 7.51% | 17.27% | 0.28 / 0.60 s | 694 |
| 1,000 ms | 11.44% | 19.22% | 0.52 / 1.04 s | 825 |

Validation CER was 2.15% for the same model, so most of the gap had to come from decoding or evaluation. Reading the
transcripts showed three causes:

1. Repeated phrases. With only 2 tokens re-checked and up to 28 new tokens allowed per chunk, the decoder could
   run ahead of the audio, then append a phrase it had already written.
2. Context reset at 30 s. The evaluation padded every clip with a chunk of silence; for clips close to 30 s this
   pushed the stream past Whisper's 3,000-frame window, the decoder reset its context, and the whole transcript was
   lost. Padding now stops at the window boundary.
3. Lag measured by position. Lag compared the *n*-th reference word with the *n*-th transcript word, so a single
   inserted word made every later word look late or never committed. Words are now matched by edit-distance
   alignment.

A guard was also needed so a long look-back never reaches into the special tokens at the start of the sequence.

## Decoding grid

Pilot checkpoint, 100 test clips, after the fixes above:

| Rollback *k* | Max new tokens *n* | Other | 300 ms CER / WER | 300 ms lag median / p90 | 600 ms CER / WER | 600 ms lag median / p90 |
|---|---|---|---|---|---|---|
| 2 | unlimited | | 8.37% / 22.73% | 0.14 / 0.40 s | 6.73% / 17.00% | 0.28 / 0.60 s |
| 4 | unlimited | | 7.84% / 20.75% | 0.14 / 0.42 s | 6.55% / 15.91% | 0.28 / 0.64 s |
| 8 | unlimited | | 7.23% / 18.77% | 0.14 / 0.46 s | 6.57% / 16.40% | 0.28 / 0.64 s |
| 4 | unlimited | no repeated 12-grams | 6.93% / 19.96% | 0.14 / 0.42 s | 6.02% / 15.51% | 0.28 / 0.64 s |
| 4 | 8 | | 7.10% / 19.96% | 0.14 / 0.42 s | 5.65% / 14.92% | 0.32 / 0.64 s |
| 8 | 5 | | 5.48% / 16.90% | 0.14 / 0.48 s | 4.64% / 13.93% | **0.40 / 0.84 s** |
| **8** | **8** | | **5.45% / 16.80%** | **0.14 / 0.46 s** | 4.99% / 14.33% | **0.32 / 0.64 s** |
| 8 | 12 | | 6.50% / 17.98% | 0.14 / 0.46 s | 5.63% / 15.42% | 0.28 / 0.60 s |

Rollback 8 with at most 8 new tokens per chunk was chosen: best at 300 ms, and only a cap of 5 did better at 600 ms,
at the cost of 80 ms more lag. Blocking repeated 12-grams helped less and also blocked a genuine repetition in 4:113,
so it was dropped. On the full 300-clip sample the pilot scored 5.76% CER at 300 ms with these settings.

## Restart-tolerant scoring

After the full run, the clips with the highest error at 300 ms all showed the same pattern: a phrase written twice,
for example «حَتَّى تَأْتِيَهُمُ السَّاعَةُ بَغْتَةً» twice in 22:55. Each repeat began at a natural restart point
(حَتَّى, وَلَكِنْ, إِنَّ الَّذِينَ). Listening confirmed that the reciter had stopped and restarted: the model
transcribed the audio correctly, and the reference, being the written ayah, simply lacks the repeat. The
restart-tolerant score drops one copy of an immediately repeated span of at least two words when the reference has no
repeat there. At step 17,400 it changed 300 ms CER from 2.02% to 1.16%, so restarts accounted for about 40% of the
measured error. Later checkpoints write out more restarts, which raises their raw CER even as their restart-tolerant
CER falls; the raw score is always reported alongside.

## Results by checkpoint

| Checkpoint | 300 ms CER raw / RT | WER raw / RT | Lag median / p90 | Perfect clips | Restarts | 600 ms CER raw / RT | WER raw / RT | Lag median / p90 | Perfect clips |
|---|---|---|---|---|---|---|---|---|---|
| Epoch 1 (13,004) | 2.61% / n/a | 7.87% / n/a | 0.16 / 0.38 s | n/a | n/a | 1.95% / n/a | 5.89% / n/a | 0.32 / 0.64 s | n/a |
| 17,400 | 2.02% / 1.16% | 6.70% / 5.82% | 0.16 / 0.36 s | 206 | 6 | 1.71% / 1.00% | 5.11% / 4.36% | 0.32 / 0.64 s | 218 |
| 22,800 | 2.25% / 1.32% | 5.95% / 5.01% | 0.14 / 0.32 s | 214 | 7 | 1.87% / 0.87% | 4.78% / 3.77% | 0.28 / 0.60 s | 225 |
| **24,900** | 2.41% / 1.25% | 6.11% / 4.94% | 0.14 / 0.34 s | 209 | 9 | 2.10% / **0.70%** | 4.75% / **3.35%** | 0.32 / 0.60 s | 226 |
| Final (26,010) | 2.18% / 1.14% | 5.72% / 4.68% | 0.16 / 0.38 s | 210 | 8 | 1.76% / 0.91% | 4.68% / 3.84% | 0.32 / 0.64 s | 223 |

Perfect clips are out of 300; "Restarts" counts clips where the restart-tolerant score removed a span at 300 ms.
Differences of a tenth of a point at 300 ms are within the noise of a 300-clip sample (about 3,075 words and 25,000
characters).

## What the remaining errors look like

Typical errors at 300 ms are single letters that sound alike, often in recordings where the distinction is hard to
hear:

| Reference | Transcript |
|---|---|
| فَحَدِّثْ | فَحَدِّذْ |
| إِنَاثًا | إِلَاثًا |
| جِذْعِ … قَبْلَ | جِزْعِ … قَبْنَ |
| الطَّيِّبَاتِ | الضَّيِّبَاتِ |
| مَحَارِيبَ | مَحَالِيبَ |

A token-level trace of one long ayah (7:176, 28.7 s) shows how the decoder behaves: almost every letter and diacritic
is its own token (226 tokens for 26 words), the rollback rule takes back and restores short spans as evidence
arrives, and the transcript can trail the audio by a few seconds near the end of a long, densely voweled ayah.
Losing the end of a clip this way is rare: 1 of 300 clips at step 17,400.

## Untrained baseline

The same causal model with the adapters zeroed (50 clips, 300 ms) produces runaway text: CER 775%, WER 2,838%, and no
word ever stabilizes.
