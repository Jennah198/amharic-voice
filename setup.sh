#!/usr/bin/env bash
# One-time setup (needs internet). After this, the app runs fully offline.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

get() { # url dest sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet 2>/dev/null; then return; fi
  mkdir -p "$(dirname "$2")"
  echo "downloading $2"
  curl -fL --retry 5 -C - -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --quiet || { echo "checksum failed for $2"; exit 1; }
}
A=https://huggingface.co/addisai/addis-scribe-streaming/resolve/main/xbec3714bf3b2/asr/onnx/320ms/int8
get $A/tokens.txt        models/addis/tokens.txt        2b673612995f890122f5e2ca237a91d87ff4038db643a1fcbe971d81b44c16c7
get $A/decoder.onnx      models/addis/decoder.onnx      92bbe2fc616b562914b8f03d90b0cfeb76b937cfd967af9feb442584d848bb53
get $A/joiner.onnx       models/addis/joiner.onnx       ed19f12dcac0bee2e7e454e3ee495a5b931d291dd89a0d5ca37a52913a8d670a
get $A/encoder.onnx      models/addis/encoder.onnx      7b6f5ae89d3f89c5e2d9a6e4b64abf42b5f66b5bd02aea5564b9eb00f9a47966
get $A/encoder.onnx.data models/addis/encoder.onnx.data 50038e6420fe9071ff444c88c2960562e1d52481fc032955f8e158e02e95c0f6
W=https://huggingface.co/Systran/faster-whisper-base.en/resolve/main
get $W/config.json     models/whisper-base.en/config.json     f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb
get $W/model.bin       models/whisper-base.en/model.bin       2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef
get $W/tokenizer.json  models/whisper-base.en/tokenizer.json  929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
get $W/vocabulary.txt  models/whisper-base.en/vocabulary.txt  ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
echo "Setup complete. Start the app with ./run.sh"
