"""Rule-based spoken emoji commands.

A command is: [የ]<words from emojis.json> <the word ኢሞጂ or 'emoji'>.
Only that exact pattern is replaced. Nothing else in the transcript is touched,
and nothing is ever inserted without the spoken trigger word.
"""
import json
import re
import unicodedata
from pathlib import Path

DICT_FILE = Path(__file__).with_name("emojis.json")

# Homophone letter families folded for matching only (8 code points per family).
_FOLD = {}
for src, dst in [(0x1210, 0x1200), (0x1280, 0x1200), (0x1220, 0x1230), (0x12D0, 0x12A0), (0x1340, 0x1338)]:
    for k in range(8):
        _FOLD[src + k] = dst + k

# How ASR output tends to spell the trigger word, with possessive/plural/object suffixes.
_TRIGGER = re.compile(
    r"^(?:[ኢእኤአ]ሞ[ጂጅዢ]|[ኢእኤ]ሞጂ|ኢሞጅ|emoji|emojis|imoji|emoj)(?:ው|ዉ|ን|ውን|ዎች|ዎችን|ዎቹ)?$",
    re.IGNORECASE,
)
_PUNCT = "።፣፤፥፦፧፨.,!?;:…"
_MAX_WORDS = 3


def _fold(s):
    return unicodedata.normalize("NFC", s).translate(_FOLD).lower()


def _key(words):
    w = [_fold(x) for x in words]
    if w and len(w[0]) > 1 and w[0].startswith("የ"):
        w[0] = w[0][1:]
    return " ".join(w)


def load(path=DICT_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    table = {}
    for entry in data["emojis"]:
        for phrase in entry["say"]:
            table[_key(phrase.split())] = entry["emoji"]
    return table


_TABLE = load()


def apply(text, table=None):
    """Replace spoken emoji commands in text. Returns the new text."""
    table = table or _TABLE
    tokens = text.split(" ")
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        core = tok.strip(_PUNCT)
        if core and _TRIGGER.match(core):
            # Look back over words already emitted, longest phrase first; never across sentence punctuation.
            for n in range(min(_MAX_WORDS, len(out)), 0, -1):
                prev = out[-n:]
                if any(p and p[-1] in _PUNCT for p in prev):
                    continue
                emoji = table.get(_key(prev))
                if emoji:
                    del out[-n:]
                    out.append(emoji)
                    break
            else:
                out.append(tok)  # trigger word with no known emoji: leave it as spoken
            i += 1
            continue
        out.append(tok)
        i += 1
    result = " ".join(out)
    return re.sub(r" {2,}", " ", result).strip()
