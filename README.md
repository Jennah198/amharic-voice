# ቃል: local Amharic voice to text

Speak Amharic, get Amharic text in Ge'ez script. English words you mix in are put back in
English, and spoken emoji commands (የሳቅ ኢሞጂ → 😂) become emojis. Everything runs on this
computer: no account, no cloud, no internet needed after setup.

## Run it

```bash
./setup.sh   # once, needs internet: Python packages + ~780 MB of models, checksum-verified
./run.sh     # then open http://127.0.0.1:8765
```

Press the microphone, speak, press Stop. Text appears while you speak. After Stop it takes
about 2 seconds to check for English words and emojis, then the result is added to the editable
transcript. Copy, Download .txt and Clear sit under it. Your transcript is autosaved in the
browser; the recording is kept in browser memory only, for playback, and is never written to disk.

The server listens on 127.0.0.1 only, so other machines on your network cannot reach it.

## How it works

| Step | What | Why |
|---|---|---|
| Live Amharic | [Addis Scribe Streaming](https://huggingface.co/addisai/addis-scribe-streaming) int8 ONNX via sherpa-onnx | Streams in 0.32 s steps; 0.32× real time on this laptop's CPU |
| English words | [Whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en) on the whole recording, then `app/english_restore.py` | No Amharic model writes English; see below |
| Emojis | `app/emoji_rules.py` + `app/emojis.json` | Plain dictionary lookup, no AI |

**Adding emoji commands:** edit `app/emojis.json` (each entry is an emoji and the words said
before ኢሞጂ) and restart. A command only fires when the trigger word ኢሞጂ (or "emoji") is spoken.

**English restoration** replaces a Ge'ez word with an English word only when the English model
is confident, the word is a real English word, it sounds like the Ge'ez word (ሚቲንግ ≈ meeting),
and it sits in the same place in both transcripts. Short words (I, was) are only taken along
next to a confident longer English word. Borrowed words used with Amharic grammar
(የትራንስፖርት, ኮምፒውተሩን) are left in Ge'ez on purpose.

## How the model was chosen (tested on this machine, Dec 2026)

Four open models, same clips, same scoring (character/word error after folding Ge'ez homophones
and removing punctuation). FLEURS = read sentences none of the models trained on. Dialect sets =
~40 s prompted monologues from the Leyu corpus (Addis Ababa, Shewa, Gonder), 12 clips each.

| Model | License | FLEURS CER / WER | Addis Ababa | Shewa | Gonder | Speed on CPU | Live? |
|---|---|---|---|---|---|---|---|
| **Addis Scribe Streaming** (chosen) | OpenMDW-1.1 | 4.5% / 14.8% | 3.2% | 5.3% | 6.5% | 0.32× | yes |
| SaarAI Amharic-ASR v3 + LM | CC-BY-4.0 | 3.1% / 10.9% | 4.2% | 3.1%* | 4.9%* | ~0.4–0.75× | no |
| Hohe ASR + LM | CC-BY-4.0 | 4.0% / 12.9% | 3.8% | 4.1% | 5.8% | ~0.4–0.75× | no |
| Qwen3-ASR 0.6B Amharic mixed | Apache-2.0 | 8.2% / 26.6% | 17.7% | 21.5% | n/a | 1.8–2.5× | no |

\* SaarAI lists Leyu in its training data and these clips come from Leyu's training split, so its
dialect numbers may be flattering (Hohe's possibly too). FLEURS is the fair comparison.
Speed = processing time ÷ audio length (lower is faster; above 1 is slower than real time).

**Code-switching** was tested by splicing real English speech into real Amharic speech (no real
code-switched recordings were available). Every model wrote the English in Ge'ez or dropped it:
0 of 122 English words came out in English from any model alone. Hohe and SaarAI turned English
into mixed-script fragments (`nrmስcltmntrt`) that cannot be recovered. Addis Scribe and Qwen
write clean phonetic Ge'ez, which restoration can work with:

| With English restoration | English words recovered | Recovered words correct | Amharic words wrongly made English |
|---|---|---|---|
| Addis Scribe | 16% | 95% | 3 of 1,355 |
| Qwen3 mixed | 27% | 100% | ~3 of 1,335 |

Qwen recovers more English but is 6× slower and much weaker on dialect speech, so Addis Scribe
was chosen. (Other English that restoration produced on "pure" Amharic was mostly right: FLEURS
speakers really said "united states", "editing", "mixing", "ferguson".)

Reproduce: `eval/run_eval.py`, `eval/run_probe.py`, `eval/run_restore.py`; per-clip outputs in `eval/results/`.

## Known limitations (be honest with yourself about these)

- **English recall is low in testing:** most English in the test clips stays in Ge'ez. What is
  restored is almost always right. The test English was a different (British) speaker reading
  long sentences; real Ethiopian code-switching with single words like "meeting" has **not been
  measured yet**. Recording your own test clips is the most useful next step.
- **English the Amharic model drops cannot come back.** The models tend to skip unfamiliar
  sounds rather than transliterate them.
- **Emoji commands have not been tested with real speech**, only on text. If the model spells
  ኢሞጂ in a way not covered, add the spelling to the pattern in `emoji_rules.py`.
- **No punctuation.** The Amharic model outputs none, and none is added: words come out as spoken.
- **Numbers are written as words** (117 → መቶ አስራ ሰባት).
- **Spontaneous, fast or noisy speech is harder** than the read speech in FLEURS; the dialect
  monologues (3–6.5% CER) are the closest measurement to everyday use.
- **One speaker at a time.** Overlapping voices come out mangled.

## Files

```
app/server.py           local web server (127.0.0.1) + models
app/english_restore.py  English word restoration
app/soundalike.py       Ge'ez → Latin romaniser + sound-alike score
app/emoji_rules.py      emoji command matching;  app/emojis.json  the dictionary
app/static/             the page (no external fonts or scripts)
tests/                  emoji + restoration unit tests, WebSocket test client
eval/                   model comparison scripts and results
```
