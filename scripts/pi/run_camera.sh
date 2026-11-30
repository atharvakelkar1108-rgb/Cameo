#!/usr/bin/env bash
# Start llama-server (GGUF model) and the Pi camera event runner together.
#
#   bash scripts/pi/run_camera.sh --detect-only    # instant event detection, NO model needed
#   bash scripts/pi/run_camera.sh --check          # test camera + model once
#   bash scripts/pi/run_camera.sh                  # detect events AND caption them (slow captions)
#   bash scripts/pi/run_camera.sh --duration 300   # any camera_events.py option works
#
# llama-server uses 3 of the Pi's 4 cores by default so the capture loop and the
# event detector keep one core (override with LLAMACPP_THREADS).
set -euo pipefail

cd "$(dirname "$0")/../.."          # project root

# Detect-only mode needs no model: do not start llama-server at all.
for arg in "$@"; do
    if [ "$arg" = "--detect-only" ]; then
        exec python scripts/pi/camera_events.py "$@"
    fi
done

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/cameo/models}"
PORT="${LLAMACPP_PORT:-8080}"
THREADS="${LLAMACPP_THREADS:-3}"
MODEL_FILE="${MODEL_FILE:-SmolVLM-256M-Instruct-Q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-SmolVLM-256M-Instruct-Q8_0.gguf}"

SERVER="$LLAMA_DIR/build/bin/llama-server"
for f in "$SERVER" "$MODEL_DIR/$MODEL_FILE" "$MODEL_DIR/$MMPROJ_FILE"; do
    [ -e "$f" ] || { echo "Missing: $f  (run scripts/pi/setup_llamacpp.sh first)"; exit 1; }
done

"$SERVER" -m "$MODEL_DIR/$MODEL_FILE" --mmproj "$MODEL_DIR/$MMPROJ_FILE" \
    --host 127.0.0.1 --port "$PORT" -c 2048 -t "$THREADS" -np 1 \
    > llama-server.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
echo "llama-server started (pid $SERVER_PID, log: llama-server.log)"

python scripts/pi/camera_events.py --url "http://127.0.0.1:$PORT" "$@"
