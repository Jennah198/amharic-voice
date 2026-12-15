"""Put English words back in English.

The Amharic model writes everything in Ge'ez, so a spoken English word comes out
transliterated (meeting -> ሚቲንግ). An English-only model (Whisper base.en) runs on the
same audio. A Ge'ez word is replaced by an English word only when all of these hold:

  1. the English model is confident in that word (probability >= MIN_PROB);
  2. it is a real English word (in english_words.txt, the 60k most common);
  3. it sounds like the Ge'ez word (soundalike.similarity);
  4. it sits in the same order in both transcripts (monotonic alignment).

Pass 1 finds anchors among longer words, where a false match is unlikely.
Pass 2 extends each anchor to its neighbours, so short words inside an English
phrase ("I was feeling sick") come along, but a lone short word never does.
Nothing else in the transcript is changed.
"""
import re
from pathlib import Path

from soundalike import similarity

MIN_PROB = 0.75
ANCHOR_MIN_LEN = 4
ANCHOR_SIM = 0.80
NEIGHBOUR_SIM = 0.62
NEIGHBOUR_PROB = 0.50
# Whisper writes some words as abbreviations; compare and print the spoken form.
_ABBREV = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint", "vs": "versus", "ok": "okay"}

_WORDS = set(Path(__file__).with_name("english_words.txt").read_text().split())
_GEEZ = re.compile(r"[ሀ-፿]")
_EN_PUNCT = ".,!?;:\"()[]"


class EnWord:
    __slots__ = ("text", "key", "prob", "start", "end")

    def __init__(self, text, prob, start=0.0, end=0.0):
        self.text = text.strip().strip(_EN_PUNCT)
        self.key = self.text.lower()
        if self.key in _ABBREV:
            self.text = self.key = _ABBREV[self.key]
        self.prob = prob
        self.start, self.end = start, end

    def usable(self, min_prob):
        return self.prob >= min_prob and self.key in _WORDS


# Amharic grammar attached to a borrowed word (የትራንስፖርት "of transport", ኮምፒውተሩን "the computer (obj)")
# means the speaker is using it as an Amharic word: leave it in Ge'ez.
_PREFIXES = ("እንደ", "ስለ", "ከነ", "የ", "በ", "ለ", "ከ", "ወደ")
_SUFFIXES = ("ዎቹን", "ዎችን", "ዎቹ", "ዎች", "ኦች", "ውን", "ሩን", "ቱን", "ን", "ው", "ዋ", "ም", "ና")


def _stems(geez):
    for p in ("",) + _PREFIXES:
        if not geez.startswith(p):
            continue
        rest = geez[len(p):]
        for s in ("",) + _SUFFIXES:
            if rest.endswith(s) and len(rest) - len(s) >= 2 and (p or s):
                yield rest[: len(rest) - len(s)] if s else rest


def _match(geez: str, en_key: str, threshold: float) -> bool:
    from soundalike import romanize

    if en_key == "i":  # no consonants to compare; Ge'ez writes the pronoun I as አይ / ኣይ
        return geez in ("አይ", "ኣይ", "ዓይ")
    r = romanize(geez)
    if not r or not 0.5 <= len(r) / max(len(en_key), 1) <= 2.0:
        return False
    s = similarity(geez, en_key)
    if s < threshold:
        return False
    # An affixed form that matches at least as well once the affix is removed is an inflected loanword.
    return not any(similarity(stem, en_key) >= s - 0.02 for stem in _stems(geez))


def _display(w: EnWord) -> str:
    t = w.text
    if t.lower() in ("i", "i'm", "i've", "i'll", "i'd"):
        return "I" + t[1:].lower()
    if t[:1].isupper() and t[1:].islower() and t.lower() in _WORDS:
        return t.lower()  # Whisper capitalises sentence starts; keep the speaker's word plain
    return t


def _anchors(am, en):
    """Monotonic alignment (DP) of Amharic words to confident long English words. Returns {i: j}."""
    n, m = len(am), len(en)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        a = am[i - 1]
        for j in range(1, m + 1):
            best, arg = score[i - 1][j], "up"
            if score[i][j - 1] > best:
                best, arg = score[i][j - 1], "left"
            e = en[j - 1]
            if _GEEZ.search(a) and e.usable(MIN_PROB) and len(e.key) >= ANCHOR_MIN_LEN and _match(a, e.key, ANCHOR_SIM):
                s = similarity(a, e.key)
                if score[i - 1][j - 1] + s > best:
                    best, arg = score[i - 1][j - 1] + s, "diag"
            score[i][j], back[i][j] = best, arg
    pairs, i, j = {}, n, m
    while i and j:
        arg = back[i][j]
        if arg == "diag":
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif arg == "up":
            i -= 1
        else:
            j -= 1
    return pairs


def restore(am_text: str, en_words: list) -> str:
    am = am_text.split()
    if not am or not en_words:
        return am_text
    pairs = _anchors(am, en_words)
    used_en = set(pairs.values())
    # Pass 2: grow each anchor outward while neighbours in both transcripts match.
    for i0, j0 in sorted(pairs.items()):
        for step in (-1, 1):
            i, j = i0 + step, j0 + step
            while 0 <= i < len(am) and 0 <= j < len(en_words) and i not in pairs and j not in used_en:
                e = en_words[j]
                if not (_GEEZ.search(am[i]) and e.usable(NEIGHBOUR_PROB) and _match(am[i], e.key, NEIGHBOUR_SIM)):
                    break
                pairs[i] = j
                used_en.add(j)
                i, j = i + step, j + step
    out = []
    for i, w in enumerate(am):
        if i in pairs:
            trail = re.search(r"[።፣፤፥፦፧.,!?]+$", w)  # keep punctuation the Amharic model put after the word
            out.append(_display(en_words[pairs[i]]) + (trail.group(0) if trail else ""))
        else:
            out.append(w)
    return " ".join(out)
