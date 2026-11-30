# Cameo - complete run guide

Follow the steps in order. Every command is for **PowerShell on Windows**, run
from the project root with the virtual environment active, unless it says
"on the Pi".

Contents: [A. Setup](#a-setup) | [B. Verify](#b-verify-the-code) |
[C. Check INT8 captions](#c-check-that-int8-captions-work) |
[D. Tidy results](#d-tidy-the-results-folder) | [E. Benchmark](#e-benchmark-the-models) |
[F. Run the app](#f-run-the-web-app) | [G. llama.cpp on PC](#g-the-llamacpp-backend-on-your-pc) |
[H. Raspberry Pi](#h-raspberry-pi) | [I. Time-lapse](#i-time-lapse) |
[J. Troubleshooting](#j-troubleshooting) | [K. Not done / limits](#k-what-is-not-done-and-known-limits)

---

## A. Setup
```powershell
Set-Location "C:\Users\athar\Downloads\Cameo-project-modified"
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
If you extracted the project somewhere else, replace the path with that
project folder. If PowerShell blocks activation, use
`.venv\Scripts\activate.bat` from Command Prompt. Install the optional test
runner if it is not already available:

```powershell
python -m pip install pytest
```
`requirements.txt` now includes `datasets` (the original project imported it
but never listed it). If a script stops with *Missing Python packages*, run the
same `pip install -r requirements.txt` again.

## B. Verify the code
```powershell
python -m pytest tests -q
```
Expected: all tests pass (about 96). If any fail, stop and send me the output.

## C. Check that INT8 captions work
Use a real photo (a webcam snapshot or any JPG):
```powershell
python scripts/11_diagnose_int8.py path\to\photo.jpg
```
It prints the **raw** model output for four variants: FP32, the old INT8 (every
layer quantized), INT8 of the text decoder only (default), and INT8 of the text
decoder + vision encoder with only `lm_head` kept FP32 (smaller).

**Why this matters for the Pi:** the text-only INT8 file is about **675 MB**
(FP32 is 978 MB, the old all-layer INT8 was 330 MB), so it saves little RAM.
Pick the *smallest* INT8 that still gives sensible captions:
* old = garbage, text-only fine, text+vision fine -> use the smaller one:
  add `--int8-scope text+vision` in step E and set `CAMEO_INT8_SCOPE=text+vision`
  for the app;
* old = garbage, text-only fine, text+vision garbage -> the vision encoder cannot
  be quantized; keep the default (text-only);
* all INT8 variants give short but sensible sentences -> the old caption
  validator was the only problem; use the smallest;
* every INT8 variant is garbage -> send me the output.

## D. Tidy the results folder
Back up first (the next step overwrites `baseline.json` and
`quantized_dynamic.json` with corrected numbers):
```powershell
mkdir archive -Force
Copy-Item results archive\results_backup -Recurse
```
Pruning gave no size reduction and the combined model scored worst, so move
those out of the active set (they are archived, not deleted):
```powershell
Move-Item results\pruned_model.pt, results\optimized_model.pt archive\ -ErrorAction SilentlyContinue
Move-Item results\pruned.json, results\optimized.json archive\ -ErrorAction SilentlyContinue
Remove-Item results\quantized_model.pt -ErrorAction SilentlyContinue   # stale: built with the old INT8
```
Afterwards the "SmolVLM Pruned" and "SmolVLM INT8 + Pruned" entries in the
web app's model dropdown will report "Saved model not found" - use *Auto*,
FP32, INT8 or the SmolVLM2 entries instead.

## E. Benchmark the models
`scripts/12_benchmark_variants.py` replaces scripts 01/02 for the numbers.
It measures each variant in a **fresh process** with the app's own prompt, and
writes `isolated_footprint_mb` (what the resource-aware selector needs).

0. Decide the INT8 scope from step C (default `text`; or add
   `--int8-scope text+vision` to every command below).
1. Quick check (5 images, about a minute per variant after the downloads):
   ```powershell
   python scripts/12_benchmark_variants.py --n-samples 5
   ```
   The script checks for missing packages first and stops immediately with the
   install command. It re-quantizes only when the saved INT8 file was built with a
   different recipe/scope (add `--rebuild` to force). If any variant fails, it
   says so at the end and does **not** present old numbers as new ones.
   SmolVLM2 downloads its weights the first time (internet needed).
2. Full run. All four variants, 200 images each, can take a long time on a
   CPU, so run them one at a time if you prefer:
   ```powershell
   python scripts/12_benchmark_variants.py --variants baseline quantized
   python scripts/12_benchmark_variants.py --variants smolvlm2_baseline smolvlm2_quantized
   ```
3. Build the comparison table and charts, then try the selector:
   ```powershell
   python scripts/06_benchmark.py
   python scripts/07_resource_selector.py
   ```
What to look at in the table: `isolated_footprint_mb` (INT8 should now be
**below** FP32), `mean_latency_ms`, `bleu4`, and `invalid_caption_rate`
(share of captions the app would reject - high for INT8 means it is still
broken). Differences of a few hundredths in BLEU on 200 images are noise.

## F. Run the web app
```powershell
python webapp/app.py
```
Open http://127.0.0.1:5000 .
* **Image / VQA tab:** upload a picture, caption it or ask a question.
* **Live camera / video:** allow the browser camera, start live inference,
  and walk into view. Each frame response now also contains
  `presence` (`state`, `event` = `entered` / `left` / `background_reset`).
  A caption is triggered by the frame-difference gate **or** by a presence
  event, never twice for the same entry or exit.
* **Model choice:** *Auto* lets the resource-aware selector choose among the
  variants that have result files (now including SmolVLM2). You can also pick
  one manually.
* **Video event sensitivity:** set the initial threshold in the AI Workspace;
  lower values generally increase event-triggered calls. To derive a value from
  annotations, run `scripts/calibrate_event_gate.py` with separate calibration
  and held-out manifests as described in `README.md`, then enter its
  recommendation in the slider.
* **Model Compressor:** open the sidebar page and upload a local Hugging Face
  model ZIP containing `config.json`, processor files, and `.safetensors`
  weights. Pickle checkpoints and remote custom code are rejected. The app
  applies dynamic INT8 to explicitly identified text-decoder Linear layers;
  optional pruning is not quality-tested. Downloaded bundles include
  `load_compressed_model.py`; run it after extracting the ZIP into an
  environment with compatible `torch`, `transformers`, and `safetensors`.
* **Review Pack:** open this page to export the currently available local
  benchmark evidence as Markdown or JSON. For fresh evidence, first run
  `python scripts/12_benchmark_variants.py --n-samples 5` and
  `python scripts/06_benchmark.py`. Report-generation time is not presented as
  the benchmark run time.

Useful environment variables (set before starting, e.g. `$env:NAME = "value"`):

| Variable | Meaning |
|---|---|
| `CAMEO_PRELOAD_MODEL` | comma-separated variant keys to load at startup |
| `CAMEO_PRELOAD=0` | do not preload any model at startup (load on first use) |
| `CAMEO_IMAGE_SPLITTING=1` | turn SmolVLM image splitting back on (slower) |
| `CAMEO_BACKEND=llamacpp` | use a llama.cpp server instead of PyTorch |
| `LLAMACPP_URL` | llama-server address (default `http://127.0.0.1:8080`) |

Presence can be switched off per session by sending `"presence_infer": false`
in the video session settings (events are still reported).

## G. The llama.cpp backend on your PC
Proves the GGUF path that the Pi will use. Details in `PI_SETUP.md`.
```powershell
# window 1 - download a Windows CPU build from the llama.cpp GitHub releases, then:
.\llama-server.exe -hf ggml-org/SmolVLM-256M-Instruct-GGUF --port 8080
# window 2
$env:CAMEO_BACKEND = "llamacpp"
python webapp/app.py
```

**Which model runs where.** The PyTorch models (FP32 978 MB, INT8 675 MB) are
for the PC only. The Pi runs the **GGUF** pair through llama.cpp (about 279 MB of
files for the default Q8_0, see `PI_SETUP.md`), so the INT8 file sizes above do
not decide whether the Pi can run it.

To compare GGUF quantizations (quality, speed, memory) with llama-server running:
```powershell
python scripts/13_check_gguf.py --name q8_0 --n-samples 20
```

## H. Raspberry Pi
No Pi (or giving up on it)? Follow `SIMULATION_ONLY_PLAN.md`. SSH not working? `PI_SSH_TROUBLESHOOTING.md`. No Pi access? Rehearse the camera pipeline
on the laptop with `PC_REHEARSAL.md`. Testing with the camera module: `PI_TEST_GUIDE.md`.

You have a Pi 3-class board (1 GB RAM). PyTorch will not fit, so use the
llama.cpp backend.
1. **Flash** Raspberry Pi OS Lite **64-bit** with Raspberry Pi Imager; in its
   settings (Ctrl+Shift+X) set hostname, user, password, Wi-Fi and enable SSH.
2. **Assemble with power off:** camera ribbon (blue side toward the Ethernet
   port), SD card, power. Boot, then from the laptop:
   `ssh youruser@yourhostname.local`
3. **Camera test (on the Pi):** `rpicam-hello --list-cameras` then
   `rpicam-still -o test.jpg`
4. **Swap (on the Pi):** the method depends on the OS release (trixie uses
   `/etc/rpi/swap.conf`, older releases `dphys-swapfile`); follow section 3 of
   `PI_TEST_GUIDE.md`.
5. **Copy the project (from the PC).** Do not copy `.venv` or any `.pt` file:
   ```powershell
   ssh youruser@yourhostname.local "mkdir -p ~/cameo"
   scp -r utils webapp scripts results requirements-pi-llamacpp.txt PI_SETUP.md youruser@yourhostname.local:~/cameo/
   ```
6. **Install and run (on the Pi):**
   ```bash
   cd ~/cameo
   sudo apt install -y python3-venv python3-picamera2 ffmpeg
   python3 -m venv --system-site-packages venv && source venv/bin/activate
   pip install -r requirements-pi-llamacpp.txt
   sed -i 's/\r$//' scripts/pi/*.sh          # only needed if bash complains about \r
   bash scripts/pi/setup_llamacpp.sh         # builds llama-server + downloads the GGUF (slow, one time)
   bash scripts/pi/run_pi.sh                 # starts llama-server and the web app
   ```
7. **Open the web app from the laptop** (it listens on the Pi's localhost). This
   path uses your **laptop's** webcam. To test the Pi's own **camera module**, skip
   this step and follow **`PI_TEST_GUIDE.md`** (it uses `scripts/pi/run_camera.sh`):
   ```powershell
   ssh -L 5000:localhost:5000 youruser@yourhostname.local
   ```
   then browse to http://localhost:5000 . In this mode the **browser's**
   camera (your laptop webcam) provides the frames and the Pi runs the model.
   The Pi's own camera module is used by the time-lapse tool (next section).
8. **Is the Pi OK?** `vcgencmd get_throttled` should print `0x0`;
   `vcgencmd measure_temp` shows temperature; `free -m` shows memory.
   Decide your pass/fail criteria first (caption latency, RAM under about
   800 MB without swap thrashing, stable temperature).

## I. Time-lapse
Works with the Pi camera, or `--source synthetic` for a test with no camera.
```bash
# one frame every 30 s for an hour, then build an MP4 (needs ffmpeg)
python scripts/pi/timelapse.py --out timelapse_1 --interval 30 --duration 3600 --video

# only when something changes (at least every 2 minutes), GIF output
python scripts/pi/timelapse.py --out door --mode on_change --max-interval 120 --gif

# no camera
python scripts/pi/timelapse.py --out demo --source synthetic --interval 1 --duration 10 --gif
```
Frames are `frame_000001.jpg`... plus `index.csv`. Recording stops by itself
when free space drops below `--min-free-mb` (default 500). Re-running into
the same folder continues the numbering. JPEGs are downscaled to
`--width` (default 1280) to spare the SD card.

## J. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `No module named pytest` | `python -m pip install pytest` |
| `Missing Python packages: ...` / `No module named 'datasets'` | `python -m pip install -r requirements.txt` |
| `(stale result from the OLD benchmark ...)` in the summary | That variant's new measurement failed; read the error above it |
| Fallback caption "could not produce a reliable caption" | The terminal now logs `Caption fallback used. first attempt=... retry=...`; send me that line |
| `Saved model not found: ...pruned_model.pt` | You archived pruned/optimized (step D); pick another model |
| Selector picks a model that fails to load | Remove its result JSON from `results/` or restore its weights |
| `Cannot reach llama-server` | Start `llama-server` first (or `run_pi.sh`); check `llama-server.log` |
| `bash\r: No such file` on the Pi | `sed -i 's/\r$//' scripts/pi/*.sh` |
| Pi: `Killed` / out of memory | Add swap (step H4); confirm you use the llama.cpp backend, not PyTorch |
| Presence fires on flicker / lighting | Raise `enter_fraction` in `utils/presence.py` (default 0.02) |
| Small objects missed | Objects below about 1.5% of the frame are missed by both the gate and presence. Lower `FRAME_CHANGED_PIXEL_THRESHOLD` in `utils/video_pipeline.py` (default 0.03) and `enter_fraction` in `utils/presence.py` (default 0.02), or move the camera closer |
| Gate fires too often | Raise `FRAME_CHANGED_PIXEL_THRESHOLD` toward 0.05 |

## K. What is not done, and known limits
* **Object recognition and tracking (plan item 6b) is not implemented.** It
  needs a detector choice (e.g. a MobileNet-SSD class model) that should be
  picked after measuring the Pi. Presence only reports empty/occupied; the VLM
  describes what is there.
* **Online Raspberry Pi simulators cannot run this project.** Wokwi simulates the
  Pico microcontroller, not a Pi running Linux; the QEMU-based browser simulators
  (e.g. Velxio's Pi 3, still in beta) focus on GPIO and have no camera module, and
  one reviewer could not even open the Pi 3's console; and an emulated Pi would
  make every speed or memory number meaningless. Use `PC_REHEARSAL.md` instead.
* **INT8 size vs quality is unresolved until you run step C.** Text-only INT8 is
  about 675 MB; the smaller `text+vision` option exists but is unproven on the real
  weights.
* **The gate is still blind while a caption runs in the browser web app.** The
  Pi camera runner (`scripts/pi/camera_events.py`) does NOT have this problem:
  it captions in a background thread and keeps a one-slot queue for the newest
  event. The web app would need browser-side changes I could not test.
* **Not run against real models** (no weights or Hugging Face access where this
  was built): the text-decoder-only INT8, the SmolVLM2 loading path (it assumes
  the same chat template as SmolVLM), `12_benchmark_variants.py` with real
  weights, the llama.cpp build, and everything on the Pi. Logic, API routes and
  data formats were tested with fake models; step C and E are where reality
  is checked.
* On a Pi 3 expect captions to take seconds, probably many. The vision encoder
  dominates; the event gate and presence run in milliseconds regardless.
* `results/*.json` in the zip are your OLD numbers until you run step E.
