"""Re-score saved eval JSONs (quran.eval_streaming output) with quran.scoring.

Audio is needed only for clips with a restart candidate: FastConformer's greedy transcript decides whether
the repeat is really in the audio. Clip paths in the JSON are box paths; --audio-dir finds them by name.

  python -m quran.rescore runs/eval.json --audio-dir hf_work/ea_test --fc-model-dir fc --out runs/eval-rescored.json
"""
import argparse
import json
from pathlib import Path

import soundfile as sf

from quran.align import FastConformerAligner
from quran.scoring import collapse, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_json", type=Path)
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--fc-model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--show", type=int, default=0, help="print N clips with restart candidates")
    args = ap.parse_args()

    files = {p.name: p for p in args.audio_dir.rglob("*.flac")}
    fc = FastConformerAligner(args.fc_model_dir, threads=4)
    report = json.loads(args.eval_json.read_text())
    cache, out = {}, {}
    for chunk, res in report["results"].items():
        clips = res["clips"]
        refs, hyps = [c["ref"] for c in clips], [c["hyp"] for c in clips]
        audio_texts = []
        for c in clips:
            name = Path(c["wav"]).name
            if not collapse(c["hyp"], c["ref"])[1]:
                audio_texts.append("")  # no candidate: nothing to confirm
                continue
            if name not in cache:
                audio, _ = sf.read(files[name], dtype="float32")
                cache[name] = fc.transcribe(audio)
            audio_texts.append(cache[name])
        s = score(refs, hyps, audio_texts)
        shown = 0
        for c, pc, at in zip(clips, s["per_clip"], audio_texts):
            if pc["candidates"] and shown < args.show:
                shown += 1
                print(f"--- {Path(c['wav']).name}  confirmed {len(pc['confirmed'])}/{len(pc['candidates'])}")
                for x in pc["candidates"]:
                    print(f"  repeat: {x['dropped']} | {x['kept']}")
                print(f"  FC: {at}")
        out[chunk] = {k: v for k, v in s.items() if k != "per_clip"}
        print(chunk, json.dumps(out[chunk], ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
