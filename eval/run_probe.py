"""usage: python -I eval/run_probe.py <engine>
For each probe clip, reports: share of the English reference words that appear in the output in
Latin letters, how many Ge'ez words appear where English was expected (rough), and the raw output.
"""
import json
import re
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import make_engine  # noqa: E402

eng_name = sys.argv[1]
eng = make_engine(eng_name)
hits = total = 0
latin_out = 0
rows = []
for wav in sorted((ROOT / "data/probe").glob("*.wav")):
    am1, en, am2 = wav.with_suffix(".txt").read_text().splitlines()
    a, _ = sf.read(wav, dtype="float32")
    hyp = eng(a)
    en_ref = re.findall(r"[a-z']+", en.lower())
    hyp_latin = re.findall(r"[a-z']+", hyp.lower())
    got = sum(1 for w in en_ref if w in set(hyp_latin))
    hits += got
    total += len(en_ref)
    latin_out += len(hyp_latin)
    rows.append({"clip": wav.name, "english_said": en, "english_recall": round(got / max(len(en_ref), 1), 2), "hyp": hyp})
res_file = ROOT / f"eval/results/probe__{eng_name}.jsonl"
res_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
print(json.dumps({"engine": eng_name, "english_word_recall": round(hits / max(total, 1), 3), "latin_words_in_output": latin_out, "english_words_said": total}))
