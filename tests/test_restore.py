"""English restoration on the spec's own sentences. The Amharic side is what the Amharic models
actually produce (English transliterated into Ge'ez); the English side mimics Whisper word output."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from english_restore import EnWord, restore  # noqa: E402

def W(*pairs):  # ("word", prob) ...
    return [EnWord(w, p) for w, p in pairs]

CASES = [
    # spec: ነገ presentation አለኝ እና እስካሁን preparation አልጨረስኩም
    ("ነገ ፕሬዘንቴሽን አለኝ እና እስካሁን ፕሪፓሬሽን አልጨረስኩም",
     W(("Nege", .3), ("presentation", .93), ("alleny", .2), ("and", .5), ("escahun", .2), ("preparation", .9), ("alcheraskum.", .2)),
     "ነገ presentation አለኝ እና እስካሁን preparation አልጨረስኩም"),
    # spec: ዛሬ class አልሄድኩም ምክንያቱም I was feeling sick  (phrase: short words come with the anchors)
    ("ዛሬ ክላስ አልሄድኩም ምክንያቱም አይ ዋዝ ፊሊንግ ሲክ",
     W(("Sorry", .4), ("class", .88), ("al", .2), ("hedkum", .2), ("because", .3), ("I", .8), ("was", .9), ("feeling", .97), ("sick.", .95)),
     "ዛሬ class አልሄድኩም ምክንያቱም I was feeling sick"),
    # user's test sentence
    ("እኔ ዛሬ ሚቲንግ አለኝ ግን ኦነስትሊ በጣም ደስ ብሎኛል",
     W(("And", .3), ("they", .2), ("meeting", .91), ("alone", .3), ("again", .3), ("honestly", .95), ("but", .2), ("mama", .2), ("does", .3), ("blogging", .3)),
     "እኔ ዛሬ meeting አለኝ ግን honestly በጣም ደስ ብሎኛል"),
    # Amharic-inflected loanwords stay Ge'ez
    ("ብዙ የትራንስፖርት መሳሪያዎች", W(("Many", .3), ("transport", .98), ("machines", .4)), "ብዙ የትራንስፖርት መሳሪያዎች"),
    ("ኮምፒውተሩን ከፈትኩት", W(("computer", .9), ("cafe", .3)), "ኮምፒውተሩን ከፈትኩት"),
    # pure Amharic with confident-but-unrelated Whisper words: nothing changes
    ("ዛሬ ቤት ነኝ", W(("Sorry", .97), ("bet", .95), ("now", .9)), "ዛሬ ቤት ነኝ"),
    ("በጥቂት ሚኒሰከንች የሚቆይ", W(("much", .99), ("you", .99)), "በጥቂት ሚኒሰከንች የሚቆይ"),
    # low-confidence English is not trusted even if it sounds right
    ("ዛሬ ሚቲንግ አለኝ", W(("Sorry", .3), ("meeting", .5), ("alone", .3)), "ዛሬ ሚቲንግ አለኝ"),
]

def test_restore():
    bad = []
    for am, en, want in CASES:
        got = restore(am, en)
        if got != want:
            bad.append(f"\n  in   {am}\n  want {want}\n  got  {got}")
    assert not bad, "".join(bad)

if __name__ == "__main__":
    test_restore(); print(f"{len(CASES)} restoration cases pass")
