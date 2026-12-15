"""usage: python -I eval/run_restore.py <engine>
Applies English restoration to an engine's saved transcripts:
  probe  -> English word recall/precision (want high)
  fleurs, addis, shewa, gonder (pure Amharic) -> Amharic words wrongly turned into English (want 0)
Whisper outputs are cached in eval/results/whisper__<set>.jsonl so each engine reuses them.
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

RES = ROOT / "eval/results"
CACHED_ONLY = "--cached-only" in sys.argv
_wm = None


def whisper_words(audio):
    global _wm
    if _wm is None:
        from faster_whisper import WhisperModel

        _wm = WhisperModel(str(ROOT / "models/whisper-base.en"), device="cpu", compute_type="int8", cpu_threads=4)
    segs, _ = _wm.transcribe(audio, language="en", word_timestamps=True, beam_size=1, condition_on_previous_text=False)
    return [[w.word, round(w.probability, 3), round(w.start, 2), round(w.end, 2)] for s in segs for w in s.words]


def cached_whisper(set_name, ids, audio_of):
    f = RES / f"whisper__{set_name}.jsonl"
    cache = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            cache[r["id"]] = r["words"]
    missing = [i for i in ids if i not in cache]
    if missing:
        audios = audio_of(missing)
        with open(f, "a") as fh:
            for i in missing:
                cache[i] = whisper_words(audios[i])
                fh.write(json.dumps({"id": i, "words": cache[i]}, ensure_ascii=False) + "\n")
    return cache


LATIN = re.compile(r"[A-Za-z][A-Za-z']*")


def main():
    eng = sys.argv[1]
    report = {"engine": eng}

    # Probe: English spliced into Amharic.
    rows = [json.loads(line) for line in (RES / f"probe__{eng}.jsonl").read_text().splitlines()]
    ids = [r["clip"] for r in rows]
    wc = cached_whisper("probe", ids, lambda m: {i: sf.read(ROOT / "data/probe" / i, dtype="float32")[0] for i in m})
    said = got = out_latin = correct_latin = 0
    examples = []
    for r in rows:
        fixed = restore(r["hyp"], [EnWord(*w) for w in wc[r["clip"]]])
        ref = re.findall(r"[a-z']+", r["english_said"].lower())
        hyp = [w.lower() for w in LATIN.findall(fixed)]
        said += len(ref)
        got += sum(1 for w in ref if w in hyp)
        out_latin += len(hyp)
        correct_latin += sum(1 for w in hyp if w in ref)
        examples.append({"said": r["english_said"], "before": r["hyp"], "after": fixed})
    report["probe_english_recall"] = round(got / max(said, 1), 3)
    report["probe_english_precision"] = round(correct_latin / max(out_latin, 1), 3)

    # Pure Amharic sets: any Latin word added is a false replacement.
    from run_eval import load_set

    for set_name in ("fleurs", "addis", "shewa", "gonder"):
        f = RES / f"{eng}__{set_name}.jsonl"
        if not f.exists() or (CACHED_ONLY and not (RES / f"whisper__{set_name}.jsonl").exists()):
            continue
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        n = len(rows)

        def audio_of(missing, set_name=set_name, n=n):
            return {cid: a for cid, a, _ in load_set(set_name, n) if cid in set(missing)}

        wc = cached_whisper(set_name, [r["id"] for r in rows], audio_of)
        words = false = 0
        for r in rows:
            fixed = restore(r["hyp"], [EnWord(*w) for w in wc[r["id"]]])
            before, after = len(LATIN.findall(r["hyp"])), len(LATIN.findall(fixed))
            words += len(r["hyp"].split())
            if after > before:
                false += after - before
                examples.append({"set": set_name, "before": r["hyp"], "after": fixed})
        report[f"{set_name}_false_english"] = f"{false}/{words} words"

    (RES / f"restore__{eng}.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in examples) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
