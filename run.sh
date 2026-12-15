#!/usr/bin/env bash
# Start the local Amharic voice-to-text app: http://127.0.0.1:8765
set -euo pipefail
cd "$(dirname "$0")/app"
exec ../.venv/bin/python server.py
