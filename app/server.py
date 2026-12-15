"""Local Amharic voice-to-text server.

Runs only on this machine (127.0.0.1). Audio arrives from the browser over a WebSocket,
is transcribed by local models, and is never written to disk or sent anywhere.

  live:   Addis Scribe Streaming (Amharic, streaming RNNT) via sherpa-onnx
  on stop: Whisper base.en on the whole recording -> English words restored (english_restore.py)
           -> spoken emoji commands replaced (emoji_rules.py)
"""
import asyncio
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach for the network at run time

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

import emoji_rules
from english_restore import EnWord, restore

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
STATIC = Path(__file__).with_name("static")
SR = 16000


def load_amharic():
    d = MODELS / "addis"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.onnx"), decoder=str(d / "decoder.onnx"),
        joiner=str(d / "joiner.onnx"), num_threads=2, sample_rate=SR, feature_dim=128,
        decoding_method="greedy_search", model_type="nemo_transducer",
        # Commit a segment at natural pauses so long recordings stay fast and bounded.
        enable_endpoint_detection=True, rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.0, rule3_min_utterance_length=25,
    )


print("loading models (local files only)…", flush=True)
AM = load_amharic()
EN = WhisperModel(str(MODELS / "whisper-base.en"), device="cpu", compute_type="int8", cpu_threads=4)
print("ready", flush=True)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = np.gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def english_words(audio16: np.ndarray):
    segs, _ = EN.transcribe(audio16, language="en", word_timestamps=True, beam_size=1,
                            condition_on_previous_text=False)
    return [EnWord(w.word, w.probability, w.start, w.end) for s in segs for w in s.words]


class Session:
    """One recording: streams audio into the Amharic model, keeps the 16 kHz audio for the final pass."""

    def __init__(self, sample_rate: int):
        self.sr = sample_rate
        self.stream = AM.create_stream()
        self.committed: list[str] = []
        self.audio: list[np.ndarray] = []

    def feed(self, chunk: np.ndarray) -> str:
        self.audio.append(to_16k(chunk, self.sr))
        self.stream.accept_waveform(self.sr, chunk)
        while AM.is_ready(self.stream):
            AM.decode_stream(self.stream)
        if AM.is_endpoint(self.stream):
            text = AM.get_result(self.stream).strip()
            if text:
                self.committed.append(text)
            AM.reset(self.stream)
        return self.text()

    def text(self) -> str:
        cur = AM.get_result(self.stream).strip()
        return " ".join(self.committed + ([cur] if cur else []))

    def finish(self) -> str:
        self.stream.accept_waveform(self.sr, np.zeros(self.sr // 2, dtype=np.float32))
        self.stream.input_finished()
        while AM.is_ready(self.stream):
            AM.decode_stream(self.stream)
        am_text = self.text()
        audio = np.concatenate(self.audio) if self.audio else np.zeros(0, dtype=np.float32)
        if am_text and len(audio) > SR // 2:
            am_text = restore(am_text, english_words(audio))
        return emoji_rules.apply(am_text)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    sess = None
    try:
        while True:
            msg = await sock.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "start":
                    sess = Session(int(data.get("sampleRate", SR)))
                elif data.get("type") == "stop" and sess:
                    await sock.send_json({"type": "finishing"})
                    t = time.time()
                    final = await asyncio.to_thread(sess.finish)
                    await sock.send_json({"type": "final", "text": final, "seconds": round(time.time() - t, 1)})
                    sess = None
            elif msg.get("bytes") and sess:
                chunk = np.frombuffer(msg["bytes"], dtype=np.float32).copy()
                text = await asyncio.to_thread(sess.feed, chunk)
                await sock.send_json({"type": "partial", "text": emoji_rules.apply(text)})
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8765"))
    print(f"open http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
