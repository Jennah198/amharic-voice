"""Feed a wav through the app's WebSocket exactly like the browser does (48 kHz float32, 100 ms chunks)."""
import asyncio, json, sys, time
import numpy as np, soundfile as sf, websockets
from scipy.signal import resample_poly

async def main(path, realtime=False):
    a, sr = sf.read(path, dtype="float32")
    a = resample_poly(a, 3, 1).astype(np.float32) if sr == 16000 else a  # browser-like 48 kHz
    async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "sampleRate": 48000}))
        last = ""
        for i in range(0, len(a), 4800):
            await ws.send(a[i:i + 4800].tobytes())
            m = json.loads(await ws.recv()); last = m["text"]
            if realtime: await asyncio.sleep(0.1)
        print("LIVE :", last)
        t = time.time(); await ws.send(json.dumps({"type": "stop"}))
        while (m := json.loads(await ws.recv()))["type"] != "final": pass
        print("FINAL:", m["text"], f"  ({time.time()-t:.1f}s after stop)")

asyncio.run(main(sys.argv[1], "--realtime" in sys.argv))
