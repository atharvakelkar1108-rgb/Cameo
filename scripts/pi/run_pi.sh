#!/usr/bin/env bash
# Start llama-server (GGUF model) and the Cameo web app together.
#
#   bash scripts/pi/run_pi.sh
#
# The web app listens on 127.0.0.1:5000 (reach it from your PC with:
#   ssh -L 5000:localhost:5000 <user>@<pi-host>   then open http://localhost:5000 )
set -euo pipefail

cd "$(dirname "$0")/../.."          # project root
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/cameo/models}"
PORT="${LLAMACPP_PORT:-8080}"
THREADS="${LLAMACPP_THREADS:-4}"

MODEL_FILE="${MODEL_FILE:-SmolVLM-256M-Instruct-Q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-SmolVLM-256M-Instruct-Q8_0.gguf}"
MODEL="$MODEL_DIR/$MODEL_FILE"
MMPROJ="$MODEL_DIR/$MMPROJ_FILE"
SERVER="$LLAMA_DIR/build/bin/llama-server"

for f in "$SERVER" "$MODEL" "$MMPROJ"; do
    [ -e "$f" ] || { echo "Missing: $f  (run scripts/pi/setup_llamacpp.sh first)"; exit 1; }
done

"$SERVER" -m "$MODEL" --mmproj "$MMPROJ" \
    --host 127.0.0.1 --port "$PORT" -c 2048 -t "$THREADS" -np 1 \
    > llama-server.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
echo "llama-server started (pid $SERVER_PID, log: llama-server.log)"

export CAMEO_BACKEND=llamacpp
export LLAMACPP_URL="http://127.0.0.1:$PORT"
export LLAMACPP_READY_TIMEOUT="${LLAMACPP_READY_TIMEOUT:-180}"
python webapp/app.py
