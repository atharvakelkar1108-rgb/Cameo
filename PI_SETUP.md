# Running Cameo on a 1 GB Raspberry Pi (llama.cpp backend)

SmolVLM-256M under PyTorch needs more RAM than a Pi 3 has. The same model as a
**Q8_0 GGUF** is ~175 MB (+ ~104 MB vision projector) and runs in llama.cpp with
no PyTorch. The web app talks to `llama-server` over HTTP.

Enable it with `CAMEO_BACKEND=llamacpp` (default is the normal PyTorch backend).
Variables: `LLAMACPP_URL` (default `http://127.0.0.1:8080`),
`LLAMACPP_READY_TIMEOUT` (seconds to wait for the model to load, default 60).

## 1. Try it on your PC first (recommended)
1. Download a llama.cpp release for Windows (CPU build) from the llama.cpp
   GitHub releases page and unzip it.
2. In one PowerShell window (downloads the model + projector automatically):
   ```powershell
   .\llama-server.exe -hf ggml-org/SmolVLM-256M-Instruct-GGUF --port 8080
   ```
3. In another window, in the project folder (venv active):
   ```powershell
   $env:CAMEO_BACKEND = "llamacpp"
   python webapp/app.py
   ```
4. Open http://127.0.0.1:5000 and test captioning and the live camera.

## 2. On the Pi
```bash
sudo apt install -y python3-venv
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-pi-llamacpp.txt
bash scripts/pi/setup_llamacpp.sh      # builds llama-server, downloads the GGUF files (slow, one-time)
bash scripts/pi/run_pi.sh              # starts both processes
```
If bash complains about `\r`, the scripts picked up Windows line endings:
`sed -i 's/\r$//' scripts/pi/*.sh`.

Memory budget (approx.): model 175 MB + projector 104 MB + runtime/KV cache
(a few tens of MB) + OS + Flask. Add 2 GB of swap before building.

## Limits to expect
- A caption on a Pi 3 will take seconds, probably many. The vision encoder, not
  the text model, dominates. The event gate cannot react while a caption runs.
- `results/*.json` benchmarks describe the PyTorch variants, not the GGUF; a
  `gguf.json` result file does not exist yet, so a latency target in the UI
  has nothing to compare against.

## Choosing the GGUF files (size vs quality)

A llama.cpp model is **two files**: the language model (`*.gguf`) and the vision
projector (`mmproj-*.gguf`). Both are needed, so quote sizes as a pair.

| Files | Size | Notes |
|---|---|---|
| ggml-org Q8_0 model + Q8_0 mmproj (the default here) | about 175 + 104 = **279 MB** | official, near-lossless |
| community `teragron/quantest`: `SmolVLM-256M-Instruct-Q4.gguf` (108 MB) or `...-Q2_K.gguf` (104 MB) + `mmproj-...-Q8_0.gguf` (104 MB) | about **212 MB** | unvetted experimental upload, same base model (not a fine-tune); 2-bit in particular may hurt captions |

Sizes are from the Hugging Face file listings at the time of writing. These are
quantizations of the same SmolVLM-256M-Instruct, so they save a little RAM but
barely any time: the slow part on a Pi is encoding the image, which the text-model
quantization does not speed up.

To try another pair, override the filenames (the scripts accept
`GGUF_REPO`, `MODEL_FILE`, `MMPROJ_FILE`):
```bash
GGUF_REPO=teragron/quantest MODEL_FILE=SmolVLM-256M-Instruct-Q4.gguf \
MMPROJ_FILE=mmproj-SmolVLM-256M-Instruct-Q8_0.gguf bash scripts/pi/setup_llamacpp.sh
MODEL_FILE=SmolVLM-256M-Instruct-Q4.gguf MMPROJ_FILE=mmproj-SmolVLM-256M-Instruct-Q8_0.gguf \
bash scripts/pi/run_pi.sh
```
Then measure before trusting a smaller file, with the server running:
```bash
python scripts/13_check_gguf.py --name q4 --images ~/photos        # your own photos
python scripts/13_check_gguf.py --name q4 --n-samples 20           # Flickr30k + BLEU-4 (needs `datasets`)
```
It reports the invalid-caption rate, latency and the server's peak memory, and
saves `results/gguf_<name>.json`. Run it once per quantization and compare.
