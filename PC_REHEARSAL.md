# Rehearse the whole camera pipeline on your laptop (no Pi needed)

The Pi runner (`scripts/pi/camera_events.py`) is ordinary Python. On a PC it can use
your **laptop webcam** instead of the Pi camera module and a Windows build of
llama.cpp instead of the Pi build. Everything except the Pi hardware is the same
code, so this tests the event gate, presence detection, captioning, the status page
and the saved results today.

## What this does and does not prove
| Proves | Does not prove |
|---|---|
| The pipeline logic and event behaviour with a real camera | Caption speed on a Pi 3 (a PC is many times faster) |
| Captions are sensible; files and the status page work | That the model fits in 1 GB of Pi RAM |
| Your settings and thresholds, with real lighting | The Pi camera driver, heat, power |

For a report, label results from this as **"PC rehearsal / simulated device"**, not Pi 3
measurements.

## Steps (PowerShell, project root, venv active)
1. Install (this now includes OpenCV for the webcam):
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. **Window 1.** Start llama-server (download a Windows CPU build from the llama.cpp
   GitHub releases and unzip it; the first run downloads the model):
   ```powershell
   .\llama-server.exe -hf ggml-org/SmolVLM-256M-Instruct-GGUF --port 8080 -c 2048 -np 1
   ```
   Wait until it says it is listening.
3. **Window 2.** Test the camera and the model once:
   ```powershell
   python scripts/pi/camera_events.py --source webcam --check
   ```
   Expected: `Camera: webcam 0 (640x480)`, a capture time, and a caption of what
   your webcam sees. Another webcam? Add `--webcam-index 1`.
4. Run live and open http://localhost:8000 (no tunnel needed on a PC):
   ```powershell
   python scripts/pi/camera_events.py --source webcam --out rehearsal_1
   ```
5. Do the eight scenarios from section 7 of `PI_TEST_GUIDE.md` (empty room, walk in,
   leave, small object, lights, waving, cover the lens, 10 minutes). Results are in
   `rehearsal_1\events.jsonl` and `event_NNNN.jpg`.

## Make the model behave more like a slow device (rough stress test)
Restart llama-server with one thread: `--threads 1` (add it to the command in step 2).
Captions will take several times longer, which exercises the "slow model" behaviour:
the gate keeps watching, only the newest event is queued, and queued events that were
already described are dropped. It does **not** reproduce Pi performance.

## Simulate the Pi's resources in the model selector
The selector can be asked what it would choose for a 1 GB, 4-core device. First
re-run the benchmarks (RUN_GUIDE step E) so it uses the corrected memory numbers.
```powershell
python scripts/07_resource_selector.py --ram 1024 --cores 4 --priority auto
python scripts/07_resource_selector.py --ram 700 --cores 4 --priority memory
```
(700 MB is a rough guess at what is left after the OS.) The web app exposes the same logic at
`/api/simulate-selection`.

## Other "simulators"
Browser simulators cannot run this project; see the note in `RUN_GUIDE.md` section K
or ask me. Nothing here needs one.
