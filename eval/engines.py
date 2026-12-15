"""Thin wrappers so every candidate model is called the same way: 16 kHz mono float32 in, text out."""
import json
import re
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)


class CTCEngine:
    """wav2vec2-BERT CTC models (Hohe, SaarAI). Optional KenLM beam search."""

    def __init__(self, repo_dir, lm=True, alpha=None, beta=None):
        from transformers import AutoModelForCTC, AutoProcessor

        repo_dir = Path(repo_dir)
        self.proc = AutoProcessor.from_pretrained(repo_dir)
        self.model = AutoModelForCTC.from_pretrained(repo_dir).eval()
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        self.decoder = None
        if lm:
            from pyctcdecode import build_ctcdecoder

            lm_file = next(
                (p for p in [repo_dir / "lm/am-5gram.bin", *repo_dir.glob("language_model/*.bin"), *repo_dir.glob("language_model/*.arpa")] if p.exists()),
                None,
            )
            cfg_file = repo_dir / "lm/decoder.json"
            if cfg_file.exists():
                cfg = json.loads(cfg_file.read_text())
                alpha = alpha if alpha is not None else cfg.get("alpha")
                beta = beta if beta is not None else cfg.get("beta")
            vocab = self.tok.get_vocab()
            labels = [""] * (max(vocab.values()) + 1)
            for t, i in vocab.items():
                labels[i] = " " if t == "|" else ("" if i == self.tok.pad_token_id else t)
            self.decoder = build_ctcdecoder(labels, str(lm_file), alpha=alpha or 0.5, beta=beta or 1.0)

    def __call__(self, audio):
        x = self.proc(audio, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**x).logits
        if self.decoder:
            text = self.decoder.decode(logits[0].numpy(), beam_width=64)
        else:
            text = self.tok.batch_decode(logits.argmax(-1))[0]
        return re.sub(r"\[[A-Z]{3}\]", "", text).strip()


class QwenEngine:
    def __init__(self, repo_dir, int8=False):
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(
            str(repo_dir), dtype=torch.float32, device_map="cpu", max_inference_batch_size=1, max_new_tokens=512
        )
        if int8:
            inner = next(v for v in vars(self.model).values() if isinstance(v, torch.nn.Module))
            torch.ao.quantization.quantize_dynamic(inner, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

    def __call__(self, audio):
        return self.model.transcribe(audio=(np.asarray(audio, dtype=np.float32), 16000), language=None)[0].text.strip()


class AddisEngine:
    """Addis Scribe Streaming (cache-aware FastConformer RNNT) via sherpa-onnx. Fed in 100 ms frames,
    exactly as the live app feeds it, so evaluation measures the streaming path."""

    def __init__(self, repo_dir, threads=2):
        import sherpa_onnx

        d = str(repo_dir)
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder.onnx", decoder=f"{d}/decoder.onnx",
            joiner=f"{d}/joiner.onnx", num_threads=threads, sample_rate=16000, feature_dim=128,
            decoding_method="greedy_search", model_type="nemo_transducer",
        )

    def __call__(self, audio):
        audio = np.asarray(audio, dtype=np.float32)
        s = self.rec.create_stream()
        for i in range(0, len(audio), 1600):
            s.accept_waveform(16000, audio[i : i + 1600])
            while self.rec.is_ready(s):
                self.rec.decode_stream(s)
        s.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
        s.input_finished()
        while self.rec.is_ready(s):
            self.rec.decode_stream(s)
        return self.rec.get_result(s).strip()
