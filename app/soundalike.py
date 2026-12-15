"""Does a Ge'ez-script word sound like an English word?

Used only to confirm that an English word heard by the English model is the same
sound the Amharic model wrote in Ge'ez (e.g. ሚቲንግ ~ "meeting"). Coarse by design:
Amharic speakers and Amharic ASR render English with predictable substitutions
(th -> t/d/z, v <-> b, no short-vowel distinctions), so we compare consonant skeletons
under those equivalences, plus a looser whole-word comparison.
"""
import re
from difflib import SequenceMatcher

# Ge'ez syllabary rows: first code point -> consonant. Each row has 8 cells, vowel orders below.
_ROWS = {
    0x1200: "h", 0x1208: "l", 0x1210: "h", 0x1218: "m", 0x1220: "s", 0x1228: "r", 0x1230: "s", 0x1238: "sh",
    0x1240: "k", 0x1250: "k", 0x1260: "b", 0x1268: "v", 0x1270: "t", 0x1278: "ch", 0x1280: "h", 0x1290: "n",
    0x1298: "ny", 0x12A0: "", 0x12A8: "k", 0x12B8: "h", 0x12C8: "w", 0x12D0: "", 0x12D8: "z", 0x12E0: "zh",
    0x12E8: "y", 0x12F0: "d", 0x12F8: "d", 0x1300: "j", 0x1308: "g", 0x1318: "g", 0x1320: "t", 0x1328: "ch",
    0x1330: "p", 0x1338: "ts", 0x1340: "ts", 0x1348: "f", 0x1350: "p",
}
_VOWELS = ["e", "u", "i", "a", "e", "", "o", "wa"]
# Labialised rows (ቈ ኈ ኰ ዀ ጐ) have their own layout; treat as consonant + w + vowel.
_LAB = {0x1248: "k", 0x1288: "h", 0x12B0: "k", 0x12C0: "h", 0x1310: "g"}
_LAB_V = ["we", "", "wi", "wa", "we", "w", "", ""]


def romanize(word: str) -> str:
    out = []
    for ch in word:
        cp = ord(ch)
        base = cp - (cp - 0x1200) % 8
        if base in _ROWS and 0x1200 <= cp <= 0x1357:
            out.append(_ROWS[base] + _VOWELS[cp - base])
        elif base in _LAB:
            out.append(_LAB[base] + _LAB_V[cp - base])
        elif ch.isascii() and ch.isalpha():
            out.append(ch.lower())
    return "".join(out)


def _english_key(w: str) -> str:
    w = w.lower()
    for a, b in [("tion", "shn"), ("sion", "shn"), ("ph", "f"), ("ck", "k"), ("qu", "kw"), ("x", "ks"),
                 ("wh", "w"), ("ght", "t"), ("kn", "n"), ("wr", "r"), ("c(?=[eiy])", "s"), ("c", "k"),
                 ("q", "k"), ("y(?=[aeiou])", "Y")]:
        w = re.sub(a, b, w)
    return w


def _skeleton(s: str) -> str:
    s = s.replace("th", "t").replace("sh", "S").replace("ch", "C").replace("ts", "s").replace("ny", "n").replace("zh", "j")
    s = re.sub(r"[aeiouy'h]", "", s.lower())  # vowels, and h which Amharic ASR often drops or adds
    s = s.translate(str.maketrans({"v": "b", "z": "s", "d": "t", "g": "k", "p": "b", "j": "C", "c": "k", "q": "k"}))
    return re.sub(r"(.)\1+", r"\1", s)  # gemination / doubled letters


def similarity(geez: str, english: str) -> float:
    """0..1. Combines consonant-skeleton agreement (dominant) with whole-word agreement."""
    r = romanize(geez)
    e = _english_key(english)
    if not r or not e:
        return 0.0
    sk_r, sk_e = _skeleton(r), _skeleton(e)
    if not sk_r or not sk_e:
        return 0.0
    sk = SequenceMatcher(None, sk_r, sk_e).ratio()
    whole = SequenceMatcher(None, re.sub(r"[^a-z]", "", r), re.sub(r"[^a-z]", "", e.lower())).ratio()
    return 0.7 * sk + 0.3 * whole
