"""Progress parsing for the training dashboard, on real log lines.  .venv/bin/python tests/test_box_metrics.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vast"))
from box_metrics import cpu_percent, parse_progress, time_left

s = parse_progress("Epoch 2:   1%|          | 88/17362 [03:05<10:05:20,  0.48it/s, v_num=5, train/loss=0.168]\r", {})
assert (s["phase"], s["epoch"], s["batch"], s["batches"], s["step"]) == ("training", 2, 88, 17362, 34812), s
assert s["loss"] == 0.168 and s["bar_rate"] == 0.48
parse_progress("\x1b[AEpoch 1: 100%|█████████▉| 17360/17362 [20:01:52<00:08,  1.25s/it, v_num=4, train/loss=0.146]\r", s)
assert s["step"] == 34722 and abs(s["bar_rate"] - 0.8) < 1e-9, s
parse_progress("[2026-11-02T15:18:15Z] step 34800/52086 epoch 2 loss 0.186 kd 0.0845 lr 1.337e-05 2.11 s/step\n", s)
assert s["total"] == 52086 and s["lr"] == 1.337e-05
parse_progress("Validation DataLoader 0: 100%|██████████| 188/188 [02:38<00:00,  1.19it/s]\r", s)
assert (s["phase"], s["val_batch"], s["val_batches"]) == ("validating", 188, 188) and s["step"] == 34722
parse_progress("[2026-10-29T01:25:15Z] VAL step 34722 val/wer_epoch=0.0086 val/cer_epoch=0.0023 val/loss_epoch=0.0166\n", s)
assert s["vals"] == [dict(step=34722, wer=0.0086, cer=0.0023)]
parse_progress("Epoch 2:   1%|          | 90/17362 [03:09<10:05:20,  2.0s/it]\r", s)
assert s["phase"] == "training" and s["loss"] == 0.146  # a redraw with no loss keeps the last one

s = dict(step=34812, total=52086, batches=17362)
assert time_left(s, None) is None
assert abs(time_left(s, 0.5) - (17274 / 0.5 + 3 * 150)) < 1e-6  # 3 validation passes still ahead
assert time_left(dict(s, step=52086), 0.5) == 0
assert cpu_percent({"cpu": (100, 50)}, {"cpu": (200, 75)}) == {"cpu": 75.0}
print("ok")
