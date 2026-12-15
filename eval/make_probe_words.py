"""Second probe, closer to real use: ONE real English word inserted at a pause inside a real
Amharic sentence ("... ዛሬ meeting አለኝ ..." style). English words are cut out of LibriSpeech
clips using Whisper word timings; the Amharic is FLEURS. Writes data/probe_words/*.wav + .txt
(.txt = the English word). Still artificial: the English word is a different voice.
"""
import io, json, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import to16k
from faster_whisper import WhisperModel

out = ROOT / "data/probe_words"; out.mkdir(exist_ok=True)
wm = WhisperModel(str(ROOT / "models/whisper-base.en"), device="cpu", compute_type="int8", cpu_threads=4)
en = pd.read_parquet(ROOT / "data/english/s.parquet")
words = []
for _, r in en.iterrows():
    a, sr = sf.read(io.BytesIO(r["audio"]["bytes"])); a = to16k(a, sr)
    segs, _ = wm.transcribe(a, language="en", word_timestamps=True, beam_size=1)
    for s in segs:
        for w in s.words:
            t = w.word.strip().strip(".,!?;:").lower()
            if len(t) >= 4 and w.probability > 0.9 and t.isalpha():
                words.append((t, a[int((w.start - 0.05) * 16000): int((w.end + 0.08) * 16000)]))
seen, uniq = set(), []
for t, a in words:
    if t not in seen: seen.add(t); uniq.append((t, a))
print("english words cut:", len(uniq))

rows = pd.read_csv(ROOT / "data/fleurs/test.tsv", sep="\t", header=None, quoting=3)
refs = dict(zip(rows[1], rows[2]))
am = []
with tarfile.open(ROOT / "data/fleurs/test.tar.gz") as tf:
    for m in tf:
        fn = Path(m.name).name
        if m.isfile() and fn in refs:
            a, sr = sf.read(io.BytesIO(tf.extractfile(m).read())); am.append(to16k(a, sr))
            if len(am) >= 100 + len(uniq): break
am = am[100:]  # clips not used by the other evaluations

def quietest_point(a):
    """Lowest-energy 50 ms frame in the middle half of the clip: a pause between words."""
    f = 800; mid = range(len(a) // 4, 3 * len(a) // 4 - f, 160)
    return min(mid, key=lambda i: float(np.mean(a[i:i + f] ** 2))) + f // 2

gap = np.zeros(1280, dtype=np.float32)
for k, ((t, e), a) in enumerate(zip(uniq, am)):
    cut = quietest_point(a)
    e = e * (np.abs(a).max() / max(np.abs(e).max(), 1e-6)) * 0.8
    sf.write(out / f"w{k:02d}.wav", np.concatenate([a[:cut], gap, e, gap, a[cut:]]).astype(np.float32), 16000)
    (out / f"w{k:02d}.txt").write_text(t + "\n")
print("wrote", len(list(out.glob("*.wav"))), "clips")
