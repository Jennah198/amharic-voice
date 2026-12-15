"""Build a code-switching PROBE (not natural code-switching): real Amharic speech (FLEURS)
with a real English utterance (LibriSpeech) spliced in the middle, CS-FLEURS style.

It answers one question: when English speech appears mid-utterance, does the model write it
in Latin letters, transliterate it into Ge'ez, or drop it? Writes data/probe/*.wav + *.txt.
"""
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import to16k  # noqa: E402

N = 10
out = ROOT / "data/probe"
out.mkdir(exist_ok=True)

en = pd.read_parquet(ROOT / "data/english/s.parquet")
en_clips = []
for _, r in en.iterrows():
    a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
    a = to16k(a, sr)
    if len(a) / 16000 <= 7:
        en_clips.append((a, r["text"].lower()))
print("short english clips:", len(en_clips))

rows = pd.read_csv(ROOT / "data/fleurs/test.tsv", sep="\t", header=None, quoting=3)
refs = dict(zip(rows[1], rows[2]))
am = []
with tarfile.open(ROOT / "data/fleurs/test.tar.gz") as tf:
    for m in tf:
        fn = Path(m.name).name
        if m.isfile() and fn in refs:
            a, sr = sf.read(io.BytesIO(tf.extractfile(m).read()))
            a = to16k(a, sr)
            if len(a) / 16000 <= 8:
                am.append((a, refs[fn]))
            if len(am) >= 2 * N + 40:
                break
am = am[40:]  # don't reuse the first clips the monolingual eval scores

gap = np.zeros(int(0.25 * 16000), dtype=np.float32)
for i in range(min(N, len(en_clips))):
    (a1, t1), (a2, t2) = am[2 * i], am[2 * i + 1]
    e, te = en_clips[i]
    e = e * (np.abs(a1).max() / max(np.abs(e).max(), 1e-6))  # match loudness roughly
    sf.write(out / f"p{i:02d}.wav", np.concatenate([a1, gap, e, gap, a2]).astype(np.float32), 16000)
    (out / f"p{i:02d}.txt").write_text(f"{t1}\n{te}\n{t2}\n")
print("wrote", len(list(out.glob('*.wav'))), "probe clips to", out)
