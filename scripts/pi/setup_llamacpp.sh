#!/usr/bin/env bash
# One-time setup on the Raspberry Pi: build llama.cpp's llama-server and
# download SmolVLM-256M (Q8_0 GGUF, ~175 MB) + its vision projector (~104 MB).
#
#   bash scripts/pi/setup_llamacpp.sh
#
# NOTE: the build is slow on a Pi 3 (expect 30+ minutes). It uses 1 job on
# 1 GB boards to avoid running out of memory - add swap first (see PI_SETUP.md).
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/cameo/models}"
# Which GGUF files to download. Override to try other quantizations, e.g.
#   GGUF_REPO=someuser/somerepo MODEL_FILE=x-Q4.gguf MMPROJ_FILE=mmproj-x.gguf bash scripts/pi/setup_llamacpp.sh
GGUF_REPO="${GGUF_REPO:-ggml-org/SmolVLM-256M-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-SmolVLM-256M-Instruct-Q8_0.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-SmolVLM-256M-Instruct-Q8_0.gguf}"
BASE_URL="https://huggingface.co/$GGUF_REPO/resolve/main"

echo "==> Installing build tools"
sudo apt-get update
sudo apt-get install -y git cmake build-essential libcurl4-openssl-dev wget \
    python3-venv python3-pip

echo "==> Fetching llama.cpp"
if [ ! -d "$LLAMA_DIR" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi

echo "==> Building llama-server"
JOBS=$(awk '/MemTotal/ { print ($2 < 1500000) ? 1 : 2 }' /proc/meminfo)
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build" --target llama-server -j "$JOBS"

echo "==> Downloading model files to $MODEL_DIR"
mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"
wget -c "$BASE_URL/$MODEL_FILE"
wget -c "$BASE_URL/$MMPROJ_FILE"

echo
echo "Done. Next, test the camera and the model together:"
echo "    bash scripts/pi/run_camera.sh --check"
echo "(run_pi.sh starts the web app instead and needs the webapp/ folder.)"
