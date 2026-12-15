"""Scoring normalisation only. Never applied to what the user sees.

Folds Ge'ez homophone letter families that Amharic writers use interchangeably,
lowercases Latin, drops punctuation, collapses whitespace.
"""
import re
import unicodedata

# (first code point of family to fold, first code point of family it folds into); families are 8 wide.
_FOLD = [(0x1210, 0x1200), (0x1280, 0x1200), (0x1220, 0x1230), (0x12D0, 0x12A0), (0x1340, 0x1338)]
_MAP = {}
for src, dst in _FOLD:
    for k in range(8):
        _MAP[src + k] = dst + k
# ኸ (xa) is sometimes written for ሀ in loanwords; leave it. Fold ዉ->ው and the -ua / -wa spellings would be overreach.


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(_MAP).lower()
    s = re.sub(r"[^\w\s']|_", " ", s)  # punctuation incl. Ethiopic ። ፣ ፤ (not \w)
    return re.sub(r"\s+", " ", s).strip()
