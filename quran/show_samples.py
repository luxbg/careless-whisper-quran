"""Print ref vs hyp from an eval_streaming JSON: worst clips, a few random ones, and the CER spread.
python -m quran.show_samples runs/grid/x.json [--chunk-ms 300] [--worst 5] [--random 5]"""
import argparse
import json
import random

from quran.eval_streaming import collapse_restarts, restart_tolerant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--chunk-ms", default=None)
    ap.add_argument("--worst", type=int, default=5)
    ap.add_argument("--random", type=int, default=5)
    args = ap.parse_args()
    res = json.load(open(args.json))["results"]
    for ms, r in res.items():
        if args.chunk_ms and ms != str(args.chunk_ms):
            continue
        clips = r.get("clips") or []
        print(f"===== {ms} ms: CER {r['cer']:.2%}  WER {r['wer']:.2%}  ({len(clips)} clips)")
        if not clips:
            continue
        rt = restart_tolerant([c["ref"] for c in clips], [c["hyp"] for c in clips])
        print(f"restart-tolerant: CER {rt['cer']:.2%}  WER {rt['wer']:.2%}  ({rt['clips_with_restarts']} clips had a repeated span dropped)")
        perfect = sum(c["cer"] == 0 for c in clips)
        print(f"perfect {perfect}/{len(clips)}, CER>5%: {sum(c['cer'] > 0.05 for c in clips)}")
        picks = [("WORST", c) for c in sorted(clips, key=lambda c: -c["cer"])[:args.worst]]
        picks += [("RANDOM", c) for c in random.Random(0).sample(clips, min(args.random, len(clips)))]
        for tag, c in picks:
            print(f"\n[{tag}] {c['wav'].split('/audio/')[-1]}  cer {c['cer']:.1%}\n  REF: {c['ref']}\n  HYP: {c['hyp']}")


if __name__ == "__main__":
    main()
