"use strict";
const $ = (id) => document.getElementById(id);
const micBtn = $("mic"), stopBtn = $("stop"), statusEl = $("status"), timerEl = $("timer");
const live = $("live"), text = $("text"), notice = $("notice"), playback = $("playback");
const STORE = "qal.transcript";

let ctx, node, stream, sock, chunks = [], sampleRate = 16000, t0 = 0, tick = null, recording = false;

text.value = localStorage.getItem(STORE) || "";
text.addEventListener("input", () => localStorage.setItem(STORE, text.value));

function setStatus(msg, rec = false) { statusEl.textContent = msg; statusEl.classList.toggle("rec", rec); }
function showNotice(msg) { notice.textContent = msg; notice.hidden = !msg; }
function fmt(s) { return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }

function supported() {
  if (!window.isSecureContext) return "Open this page at http://127.0.0.1 or http://localhost so the browser allows the microphone.";
  if (!navigator.mediaDevices?.getUserMedia) return "This browser cannot record audio. Use a current Chrome, Edge, Firefox or Safari.";
  if (!window.AudioWorkletNode || !window.WebSocket) return "This browser is too old to stream audio. Use a current Chrome, Edge, Firefox or Safari.";
  return "";
}
const unsupported = supported();
if (unsupported) { showNotice(unsupported); micBtn.disabled = true; }

function openSocket() {
  return new Promise((resolve, reject) => {
    const s = new WebSocket(`ws://${location.host}/ws`);
    s.binaryType = "arraybuffer";
    s.onopen = () => resolve(s);
    s.onerror = () => reject(new Error("socket"));
  });
}

async function start() {
  showNotice("");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (e) {
    showNotice(e.name === "NotAllowedError"
      ? "Microphone access was blocked. Allow it in the browser's site settings, then try again."
      : "No microphone was found, or it is in use by another app.");
    return;
  }
  try {
    sock = await openSocket();
  } catch {
    stream.getTracks().forEach((t) => t.stop());
    showNotice("The local transcription service is not running. Start it with ./run.sh and reload this page.");
    return;
  }
  ctx = new AudioContext();
  sampleRate = ctx.sampleRate;
  await ctx.audioWorklet.addModule("/static/capture-worklet.js");
  const src = ctx.createMediaStreamSource(stream);
  node = new AudioWorkletNode(ctx, "capture");
  chunks = [];
  node.port.onmessage = (e) => {
    chunks.push(e.data);
    if (sock.readyState === WebSocket.OPEN) sock.send(e.data.buffer.slice(0));
  };
  src.connect(node);
  sock.onmessage = onMessage;
  sock.onclose = () => { if (recording) { cleanupAudio(); setIdle(); showNotice("Lost the connection to the local service."); } };
  sock.send(JSON.stringify({ type: "start", sampleRate }));

  recording = true;
  t0 = performance.now();
  tick = setInterval(() => (timerEl.textContent = fmt((performance.now() - t0) / 1000)), 250);
  timerEl.textContent = "0:00";
  micBtn.classList.add("recording");
  micBtn.setAttribute("aria-label", "Stop recording");
  stopBtn.hidden = false;
  live.hidden = false;
  live.textContent = "";
  playback.hidden = true;
  setStatus("Recording. Speak now", true);
}

function cleanupAudio() {
  clearInterval(tick);
  node?.disconnect();
  stream?.getTracks().forEach((t) => t.stop());
  ctx?.close();
}

function stop() {
  if (!recording) return;
  recording = false;
  cleanupAudio();
  micBtn.disabled = true;
  stopBtn.hidden = true;
  setStatus("Finishing: checking English words and emojis…");
  sock.send(JSON.stringify({ type: "stop" }));
  makePlayback();
}

function setIdle() {
  recording = false;
  micBtn.disabled = !!unsupported;
  micBtn.classList.remove("recording");
  micBtn.setAttribute("aria-label", "Start recording");
  stopBtn.hidden = true;
  live.hidden = true;
  setStatus("Press the microphone and speak");
}

function onMessage(e) {
  const m = JSON.parse(e.data);
  if (m.type === "partial") {
    live.textContent = m.text || "…";
  } else if (m.type === "final") {
    if (m.text) {
      const sep = text.value && !/\s$/.test(text.value) ? "\n" : "";
      text.value += sep + m.text;
      localStorage.setItem(STORE, text.value);
    }
    sock.close();
    setIdle();
    if (!m.text) showNotice("No speech was recognised in that recording.");
  }
}

function makePlayback() {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  if (!n) return;
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (let i = 0; i < c.length; i++, o += 2) v.setInt16(o, Math.max(-1, Math.min(1, c[i])) * 0x7fff, true);
  if (playback.src) URL.revokeObjectURL(playback.src);
  playback.src = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
  playback.hidden = false;
}

micBtn.addEventListener("click", () => (recording ? stop() : start()));
stopBtn.addEventListener("click", stop);

$("copy").addEventListener("click", async (ev) => {
  try { await navigator.clipboard.writeText(text.value); }
  catch { text.select(); document.execCommand("copy"); }
  ev.target.textContent = "Copied";
  setTimeout(() => (ev.target.textContent = "Copy"), 1200);
});

$("download").addEventListener("click", () => {
  const d = new Date(), p = (x) => String(x).padStart(2, "0");
  const name = `transcript-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}.txt`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text.value], { type: "text/plain;charset=utf-8" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

$("clear").addEventListener("click", () => {
  if (text.value && !confirm("Clear the whole transcript?")) return;
  text.value = "";
  localStorage.removeItem(STORE);
  text.focus();
});
