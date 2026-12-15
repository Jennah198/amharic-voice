"""usage: python -I eval/run_probe_words.py <engine> [n]
Single English word inside real Amharic speech. For each clip:
  raw      - did the Amharic model alone write the word in English? (expected: no)
  restored - after English restoration, is the word there, in English?
  extra    - other words that were wrongly turned into English
Amharic-model and Whisper outputs are cached so restoration can be re-tuned without re-running models.
"""
import json
import re
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "app"))
from english_restore import EnWord, restore  # noqa: E402
from run_restore import whisper_words  # noqa: E402

RES = ROOT / "eval/results"
eng_name = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
clips = sorted((ROOT / "data/probe_words").glob("*.wav"))[:n]


def cached(path, fn):
    cache = {}
    if path.exists():
        cache = {r["id"]: r["v"] for r in map(json.loads, path.read_text().splitlines())}
    todo = [c for c in clips if c.name not in cache]
    if todo:
        with open(path, "a") as fh:
            for c in todo:
                cache[c.name] = fn(sf.read(c, dtype="float32")[0])
                fh.write(json.dumps({"id": c.name, "v": cache[c.name]}, ensure_ascii=False) + "\n")
    return cache


eng = None


def am(audio):
    global eng
    if eng is None:
        from run_eval import make_engine

        eng = make_engine(eng_name)
    return eng(audio)


hyps = cached(RES / f"pw_{eng_name}.jsonl", am)
wh = cached(RES / "pw_whisper.jsonl", whisper_words)
raw = ok = extra = 0
miss = []
for c in clips:
    word = c.with_suffix(".txt").read_text().strip()
    h = hyps[c.name]
    fixed = restore(h, [EnWord(*w) for w in wh[c.name]])
    latin = [w.lower() for w in re.findall(r"[A-Za-z']+", fixed)]
    raw += word in [w.lower() for w in re.findall(r"[A-Za-z']+", h)]
    ok += word in latin
    extra += len([w for w in latin if w != word])
    if word not in latin:
        miss.append({"word": word, "out": fixed})
(RES / f"pw_miss_{eng_name}.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in miss) + "\n")
print(json.dumps({"engine": eng_name, "clips": len(clips), "raw_english": raw, "restored_english": ok,
                  "restored_rate": round(ok / len(clips), 3), "wrong_extra_english_words": extra}))
