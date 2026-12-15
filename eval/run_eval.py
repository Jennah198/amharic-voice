"""Score candidate models on real Amharic speech.

usage: python -I eval/run_eval.py <engine> <set> [n]
engine: hohe | hohe-greedy | saarai | saarai-greedy | qwen
set:    fleurs | addis | shewa | gonder | own
Writes per-clip outputs to eval/results/<engine>__<set>.jsonl and prints CER/WER + speed.
"""
import io
import re
import json
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torchaudio.functional as AF  # noqa: E402
import torch  # noqa: E402

from normalize import norm  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"


def to16k(a, sr):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(1)
    if sr != 16000:
        a = AF.resample(torch.from_numpy(a), sr, 16000).numpy()
    return a


def load_set(name, n):
    if name == "fleurs":
        rows = pd.read_csv(DATA / "fleurs/test.tsv", sep="\t", header=None, quoting=3)
        refs = dict(zip(rows[1], rows[2]))  # filename -> raw transcription
        out = []
        with tarfile.open(DATA / "fleurs/test.tar.gz") as tf:
            for m in tf:
                fn = Path(m.name).name
                if m.isfile() and fn in refs and not re.search(r"\d", refs[fn]):
                    a, sr = sf.read(io.BytesIO(tf.extractfile(m).read()))
                    out.append((fn, to16k(a, sr), refs[fn]))
                    if len(out) >= n:
                        break
        return out
    if name == "own":
        out = []
        for wav in sorted((DATA / "own").glob("*.wav"))[:n]:
            a, sr = sf.read(wav)
            ref = wav.with_suffix(".txt").read_text().strip()
            out.append((wav.name, to16k(a, sr), ref))
        return out
    df = pd.read_parquet(DATA / name / "s.parquet")
    acol = next(c for c in df.columns if c.lower() in ("audio", "speech"))
    tcol = next(c for c in df.columns if c.lower() in ("transcription", "text", "sentence", "transcript"))
    df = df.sample(n=min(n, len(df)), random_state=0)
    out = []
    for i, r in df.iterrows():
        a, sr = sf.read(io.BytesIO(r[acol]["bytes"]))
        out.append((str(i), to16k(a, sr), r[tcol]))
    return out


def make_engine(name):
    from engines import AddisEngine, CTCEngine, QwenEngine

    if name == "addis":
        return AddisEngine(MODELS / "addis")

    if name.startswith("hohe"):
        return CTCEngine(MODELS / "hohe", lm=not name.endswith("greedy"))
    if name.startswith("saarai"):
        return CTCEngine(MODELS / "saarai", lm=not name.endswith("greedy"), alpha=0.5, beta=1.5)
    if name in ("qwen", "qwen-int8"):
        return QwenEngine(MODELS / "qwen", int8=name.endswith("int8"))
    raise SystemExit(f"unknown engine {name}")


def main():
    eng_name, set_name = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    clips = load_set(set_name, n)
    t0 = time.time()
    eng = make_engine(eng_name)
    load_s = time.time() - t0
    out_dir = ROOT / "eval/results"
    out_dir.mkdir(exist_ok=True)
    refs, hyps, audio_s, proc_s = [], [], 0.0, 0.0
    with open(out_dir / f"{eng_name}__{set_name}.jsonl", "w") as f:
        for cid, a, ref in clips:
            t = time.time()
            hyp = eng(a)
            dt = time.time() - t
            audio_s += len(a) / 16000
            proc_s += dt
            refs.append(norm(ref))
            hyps.append(norm(hyp) or "<empty>")
            f.write(json.dumps({"id": cid, "ref": ref, "hyp": hyp, "sec": round(dt, 2)}, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "engine": eng_name,
                "set": set_name,
                "clips": len(clips),
                "cer": round(jiwer.cer(refs, hyps), 4),
                "wer": round(jiwer.wer(refs, hyps), 4),
                "audio_min": round(audio_s / 60, 1),
                "rtf": round(proc_s / audio_s, 3),
                "load_s": round(load_s, 1),
            }
        )
    )


if __name__ == "__main__":
    main()
