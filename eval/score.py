"""Re-score a saved per-clip results file: python -I eval/score.py eval/results/<engine>__<set>.jsonl"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jiwer
from normalize import norm
rows = [json.loads(l) for l in open(sys.argv[1])]
refs = [norm(r["ref"]) for r in rows]; hyps = [norm(r["hyp"]) or "<empty>" for r in rows]
print(json.dumps({"file": Path(sys.argv[1]).name, "clips": len(rows), "cer": round(jiwer.cer(refs, hyps), 4), "wer": round(jiwer.wer(refs, hyps), 4)}))
