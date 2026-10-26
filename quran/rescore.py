"""Re-score saved eval JSONs (quran.eval_streaming output) with quran.scoring.

Saved JSONs hold only final transcripts, so restarts are confirmed by the ear labels
(quran/assets/everyayah-test-restarts.json) alone; unlabeled candidates stay errors and are listed.
New candidates (another checkpoint) need labels, or a fresh eval_streaming run (commit-timing check).

  python -m quran.rescore runs/eval.json --out runs/eval-rescored.json --show 20
"""
import argparse
import json
from pathlib import Path

from quran.scoring import clip_key, label_confirm, load_labels, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--show", type=int, default=0, help="print N clips with unconfirmed repeat candidates")
    args = ap.parse_args()

    labels = load_labels()
    report = json.loads(args.eval_json.read_text())
    out = {}
    for chunk, res in report["results"].items():
        clips = res["clips"]
        keys = [clip_key(c["wav"]) for c in clips]
        s = score([c["ref"] for c in clips], [c["hyp"] for c in clips], [label_confirm(labels.get(k)) for k in keys])
        shown = 0
        for k, pc in zip(keys, s["per_clip"]):
            if len(pc["candidates"]) > len(pc["confirmed"]) and shown < args.show:
                shown += 1
                print(f"--- unconfirmed {k}: " + " | ".join(x["kept"] for x in pc["candidates"]))
        out[chunk] = {k: v for k, v in s.items() if k != "per_clip"}
        print(chunk, json.dumps(out[chunk], ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
