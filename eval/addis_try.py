import sys, time, soundfile as sf, numpy as np, sherpa_onnx
d = "models/addis"
rec = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder.onnx", decoder=f"{d}/decoder.onnx", joiner=f"{d}/joiner.onnx",
    num_threads=8, sample_rate=16000, feature_dim=128, decoding_method="greedy_search", model_type="nemo_transducer")
for wav in sys.argv[1:]:
    a, sr = sf.read(wav, dtype="float32")
    s = rec.create_stream(); t = time.time()
    for i in range(0, len(a), 1600):  # feed 100 ms frames like a microphone
        s.accept_waveform(16000, a[i:i+1600])
        while rec.is_ready(s): rec.decode_stream(s)
    s.accept_waveform(16000, np.zeros(16000, dtype=np.float32)); s.input_finished()
    while rec.is_ready(s): rec.decode_stream(s)
    dt = time.time() - t
    print(f"[{wav}] rtf={dt/(len(a)/16000):.3f}\n  {rec.get_result(s)}")
