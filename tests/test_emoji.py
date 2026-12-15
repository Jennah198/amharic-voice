import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from emoji_rules import apply  # noqa: E402

CASES = [
    # the user's own test sentence
    ("እኔ ዛሬ meeting አለኝ፣ ግን honestly በጣም ደስ ብሎኛል። የሳቅ ኢሞጂ።", "እኔ ዛሬ meeting አለኝ፣ ግን honestly በጣም ደስ ብሎኛል። 😂"),
    # the spec table
    ("የሳቅ ኢሞጂ", "😂"), ("የልቅሶ ኢሞጂ", "😭"), ("የደስታ ኢሞጂ", "😊"),
    ("የዳንስ ኢሞጂ", "💃"), ("የፍቅር ኢሞጂ", "❤️"), ("የሚያስገርም ኢሞጂ", "😮"),
    # how CTC models output it: no punctuation, mid-sentence
    ("ዛሬ ደስ ብሎኛል የሳቅ ኢሞጂ ነገ እንገናኝ", "ዛሬ ደስ ብሎኛል 😂 ነገ እንገናኝ"),
    # variations: no የ, ASR spellings of ኢሞጂ, suffixes, homophone letters, Latin 'emoji'
    ("ሳቅ ኢሞጂ", "😂"), ("የሳቅ ኢሞጅ", "😂"), ("የሳቅ እሞጂ", "😂"), ("የሳቅ ኢሞጂው", "😂"),
    ("የሣቅ ኢሞጂ", "😂"), ("የሳቅ emoji", "😂"), ("laughing emoji", "😂"), ("heart emoji", "❤️"), ("የለቅሶ ኢሞጂ", "😭"),
    # multi-word beats single word
    ("የተሰበረ ልብ ኢሞጂ", "💔"), ("የልብ ኢሞጂ", "❤️"),
    # two in a row
    ("የሳቅ ኢሞጂ የፍቅር ኢሞጂ", "😂 ❤️"),
    # must NOT change: no trigger word, unknown emoji name, emotion words alone, lookback across sentence end
    ("በጣም ሳቅኩኝ", "በጣም ሳቅኩኝ"),
    ("ደስታ ተሰምቶኛል", "ደስታ ተሰምቶኛል"),
    ("የመኪና ኢሞጂ", "የመኪና ኢሞጂ"),
    ("ሳቅ። ኢሞጂ", "ሳቅ። ኢሞጂ"),
    ("ኢሞጂ መላክ እወዳለሁ", "ኢሞጂ መላክ እወዳለሁ"),
    ("I love emoji", "I love emoji"),  # 'love' then 'emoji'... see note below
]

def test_cases():
    bad = []
    for src, want in CASES:
        got = apply(src)
        if got != want:
            bad.append(f"{src!r}\n   want {want!r}\n   got  {got!r}")
    assert not bad, "\n" + "\n".join(bad)

if __name__ == "__main__":
    test_cases(); print(f"{len(CASES)} emoji cases pass")
