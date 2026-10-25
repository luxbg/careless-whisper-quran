# Report 04: Validation analysis and checkpoint selection

## What validation measures

The training run checks itself on 1,800 validation clips (150 batches of 12). The encoder sees each whole clip under
the block-causal mask with 300 ms blocks; the decoder is given the correct previous tokens (teacher forcing) and
predicts each next one. The prediction at each position is the most likely token, and the predicted text is read
from those tokens up to the first predicted end-of-text token.

It measures how well the model has learned; the streaming evaluation measures live behaviour. Mistakes cannot compound, because each prediction starts from
the correct history, and the decoder never runs the streaming loop. It reads lower than streaming CER for that reason.

## The puzzle

In the second epoch, validation loss kept falling while validation CER rose from 0.82% at the end of epoch 1 to 1.70%
at step 22,758. Loss and CER moving in opposite directions does not fit ordinary overfitting.

## Diagnosis

Validation was re-run on stored checkpoints with every clip's prediction saved. Between epoch 1 and step 21,300, the
entire net increase in character errors came from 8 clips; without them the newer checkpoint had 235 fewer errors.
On those 8 clips the model predicted end of text almost at once and the scored transcript was empty or cut short,
although the remaining predictions were correct. Six of the eight were among the longest ayat in the set (209 to 266
characters).

The cause is in the training data pipeline: target transcripts are truncated to Whisper's limit of 448 tokens.
With every letter and diacritic a separate token, the longest ayat exceed that limit and lose their end-of-text token,
so the model never sees where those transcripts really end. Late in training it guesses wrong more often.

## Corrected CER

The corrected (positionwise) CER scores the prediction at every reference position and skips predicted end-of-text
tokens instead of stopping at them. It answers the question validation is meant to answer, whether the model
predicts the right characters, and is no longer dominated by a few early stops. The number of clips where the plain
reading ends early is reported separately.

| Checkpoint | CER raw | CER corrected | WER corrected | Loss | Ends early | Perfect clips |
|---|---|---|---|---|---|---|
| Epoch 1 (13,004) | 0.80% | 0.78% | 5.54% | 0.0270 | 2 | 1,197 |
| 17,400 | 0.73% | 0.70% | 5.15% | 0.0230 | 4 | 1,248 |
| 21,300 | 1.66% | 0.66% | 4.95% | 0.0231 | 9 | 1,260 |
| 22,800 | 0.75% | 0.64% | 4.66% | 0.0212 | 5 | 1,276 |
| **24,900** | 1.00% | **0.60%** | **4.35%** | **0.0208** | 5 | **1,301** |
| Final (26,010) | 3.49% | 0.66% | 4.82% | 0.0219 | 19 | 1,266 |

CER and WER here are pooled over all clips; the training log averages per batch, so its figures differ slightly.

![Validation CER and WER by checkpoint](figures/validation_trend.png)

With the correction, the model improves steadily through step 24,900; the final checkpoint is slightly worse on every
measure and ends long ayat early almost four times as often.

## Volatility between nearby checkpoints

Validation at step 22,758 during training gave CER 1.70% and loss 0.0246; the step-22,800 checkpoint, 42 steps later,
gave 0.70% and 0.0212. The difference is real: re-validating the final checkpoint at the training batch
size reproduced the training run's own numbers exactly (CER 3.19%, WER 7.20%, loss 0.0220), and batch size 4 versus
12 changed loss by at most 0.0001. The weights themselves move that much between nearby steps, because the learning
rate never decayed: the plateau scheduler stepped once per epoch with a patience of two, so with two epochs it never
fired and training ended at the full rate of 1e-4. A decaying schedule would likely settle the weights and recover a
little accuracy.

## Worst validation clips

The five worst clips at step 22,800 were listened to:

| Ayah | Reciter | CER | Verdict |
|---|---|---|---|
| 9:113 | muhammad_jibreel | 30.4% | very poor recording |
| 16:83 | menshawi | 17.9% | very poor recording |
| 89:7 | ahmed_neana | 17.4% | clear audio; a genuine model error (إِرَمَ written ارِرْبَ) |
| 40:60 | menshawi | 14.8% | poor recording |
| 37:17 or 56:48 (same text) | maher_al_muaiqly | 14.8% | not rated |

The original dataset audio for these clips is identical, sample for sample, to what the model saw, so preparation is
not the cause. Both Menshawi clips have no measurable energy above 4 kHz.

## Checkpoint selection

Step 24,900 was chosen. It is best on every validation measure (corrected CER, WER, loss and perfect clips), best in
streaming at 600 ms, within noise of the best at 300 ms, has the lowest lag after step 22,800, and stops long ayat
early only 5 times against 19 for the final checkpoint.
