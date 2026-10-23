"""Write an HTML page to check word timings by ear: each word is a button that
plays exactly its aligned span; "from end" plays from the word's end so you can
hear whether the word was really finished there (what training relies on).

Usage: python -m quran.listen_alignment --tsv prepared/validation.tsv --n 12 --out prepared/listen.html
Then open the HTML file in a browser (audio paths are absolute file:// URLs).
"""
import argparse
import html
from pathlib import Path

import pandas as pd

SAMPLE_RATE = 16_000

PAGE = """<!doctype html><meta charset="utf-8"><title>Alignment check</title>
<style>
body {{ font: 16px system-ui; margin: 16px; background: #fff; color: #111; }}
.clip {{ border-bottom: 1px solid #ccc; padding: 12px 0; }}
.words {{ direction: rtl; font-size: 24px; line-height: 2; }}
button {{ font: inherit; margin: 2px; padding: 2px 6px; }}
.meta {{ color: #666; font-size: 13px; }}
</style>
<p>Click a word to play its aligned span. Shift-click plays from the word's end for 1 s: you should hear the next word start, not the tail of this one.</p>
{clips}
<script>
let stopAt = null;
function play(id, start, end, shift) {{
  const a = document.getElementById(id);
  document.querySelectorAll('audio').forEach(x => {{ if (x !== a) x.pause(); }});
  a.currentTime = shift ? end : start;
  stopAt = shift ? end + 1.0 : end;
  a.play();
  a.ontimeupdate = () => {{ if (stopAt !== null && a.currentTime >= stopAt) {{ a.pause(); stopAt = null; }} }};
}}
</script>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    df = df.sample(n=min(args.n, len(df)), random_state=1)
    blocks = []
    for k, row in enumerate(df.itertuples()):
        buttons = []
        for line in open(row.tg_path, encoding="utf-8"):
            start, end, word = line.split()
            s, e = int(start) / SAMPLE_RATE, int(end) / SAMPLE_RATE
            buttons.append(f'<button onclick="play(\'a{k}\',{s:.3f},{e:.3f},event.shiftKey)" '
                           f'title="{s:.2f}–{e:.2f} s">{html.escape(word)}</button>')
        blocks.append(
            f'<div class="clip"><div class="meta">{html.escape(row.reciter)} · {row.duration:.1f} s · '
            f'score {row.align_score}</div><audio id="a{k}" controls preload="auto" '
            f'src="{Path(row.wav_path).resolve().as_uri()}"></audio><div class="words">{"".join(buttons)}</div></div>'
        )
    args.out.write_text(PAGE.format(clips="\n".join(blocks)), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
