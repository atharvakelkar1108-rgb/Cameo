# Testing Cameo on a Raspberry Pi 3 with the camera module

This is the full procedure, from an empty SD card to a recorded camera test.
Commands marked **[PC]** run in PowerShell on your Windows laptop, **[Pi]** run over
SSH on the Pi. Budget a few hours the first time: building llama.cpp on a Pi 3 is slow.

**What is being tested:** the Pi camera module watches a scene; when something
happens (a person walks in, an object appears, the lights change) the event gate
notices and the SmolVLM-256M GGUF model, running in llama.cpp, writes a caption.
The model is slow on a Pi 3, so captioning runs in a background thread while the
gate keeps watching.

**Cannot connect over SSH?** See `PI_SSH_TROUBLESHOOTING.md`. **No Pi access right now?** Rehearse on your laptop with `PC_REHEARSAL.md`.

**Not tested on hardware by me.** The logic was tested with a fake camera and a
slow fake model; everything below is where reality gets checked. If a step does not
behave as described, stop and send me the output.

---

## 0. Checklist
* Raspberry Pi 3 (check the model printed on the board), official-style power supply
  (5 V, 2.5 A) and a short good micro-USB cable.
* Camera module with its ribbon cable (the cable is normally attached to the module).
* microSD card (32 GB is fine) and a way to write it from the laptop.
* Laptop on the same Wi-Fi/network. Optional: heatsinks (strongly recommended),
  Ethernet cable (more reliable for the first setup), USB power meter.

## 1. Prepare the SD card **[PC]**
1. Install **Raspberry Pi Imager**.
2. Choose device *Raspberry Pi 3*, OS **Raspberry Pi OS Lite (64-bit)**, your SD card.
3. Open the OS settings (Ctrl+Shift+X / "Edit settings"): set hostname (e.g. `cameopi`),
   username and password, your Wi-Fi name/password/country, and **enable SSH**.
4. Write the card.

## 2. Connect the camera and boot
1. **Pi unplugged.** Find the camera connector (between the HDMI port and the
   3.5 mm audio jack). Lift the plastic clip gently.
2. Slide the ribbon in with the **blue side facing the Ethernet/USB ports** (metal
   contacts facing the HDMI side), push the clip down so the cable is held flat.
3. Insert the SD card, then power. Wait 2-3 minutes for the first boot.
4. **[PC]** `ssh youruser@cameopi.local` (if the name is not found, use the Pi's IP
   address from your router's device list).

## 3. First checks **[Pi]**
```bash
uname -m                    # must print aarch64 (64-bit). If armv7l you flashed 32-bit: re-flash.
cat /etc/os-release | head -3   # Bookworm (12) or trixie (13) are both fine
free -m                     # about 900 MB total
vcgencmd get_throttled      # 0x0 = power OK
rpicam-hello --list-cameras # must list a camera (e.g. ov5647). Nothing listed -> see section 11
rpicam-still -n -o ~/test.jpg
```
**[PC]** fetch and look at the photo: `scp youruser@cameopi.local:test.jpg .`
If the picture shows what the camera sees, the hardware works.

Check what swap you have and, if needed, make it about 2 GB (a safety net for the
build and the model). Current Raspberry Pi OS (Debian 13 "trixie") and older releases
manage swap differently, so look first:
```bash
free -h                                   # the Swap line
cat /proc/swaps
ls /etc/dphys-swapfile 2>/dev/null; cat /etc/rpi/swap.conf 2>/dev/null
```
* **`/etc/rpi/swap.conf` exists (trixie / current OS):** swap is zram plus a file, managed
  by `rpi-swap`; the old `dphys-swapfile` commands do not exist. Run
  `sudo nano /etc/rpi/swap.conf`, and under the `[File]` heading set `FixedSizeMiB=2048`
  (add the line if it is missing), then `sudo reboot`. `free -h` should then show about
  2 GB or more of swap. If the file looks different from that, send it to me.
* **`/etc/dphys-swapfile` exists (bookworm or older):**
  ```bash
  sudo sed -i 's/^#\?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/; s/^#\?CONF_MAXSWAP=.*/CONF_MAXSWAP=2048/' /etc/dphys-swapfile
  grep -E '^CONF_(SWAPSIZE|MAXSWAP)' /etc/dphys-swapfile   # both lines must print
  sudo dphys-swapfile swapoff && sudo dphys-swapfile setup && sudo dphys-swapfile swapon
  ```

Also stop Wi-Fi power saving from dropping your SSH session during long jobs:
`sudo iwconfig wlan0 power off` (lasts until the next reboot).

## 4. Copy the project **[PC]**
Do NOT copy `.venv` or the large `.pt` files in `results\`. Stage a clean bundle:
```powershell
cd "C:\path\to\Cameo-project-complete"
Remove-Item pi_bundle -Recurse -Force -ErrorAction SilentlyContinue
mkdir pi_bundle
robocopy utils pi_bundle\utils /E /XD __pycache__
robocopy scripts pi_bundle\scripts /E /XD __pycache__
Copy-Item requirements-pi-llamacpp.txt, PI_SETUP.md, PI_TEST_GUIDE.md pi_bundle\
scp -r pi_bundle youruser@cameopi.local:cameo
```
(robocopy prints a summary; exit codes below 8 mean success. `~/cameo` must not exist yet,
so that scp creates it as the copy.) **[Pi]** `ls ~/cameo` should show `utils scripts ...`.

## 4b. Updating the Pi later (do this every time you get a new zip)
Running a new script against old files on the Pi gives confusing errors (for example
`unrecognized arguments: --detect-only`, or llama-server starting when it should not). Do not
copy files one by one. From the project folder on your laptop (after unzipping the new zip):
```powershell
python scripts/push_to_pi.py --host atharva_kelkar@raspberrypi.local
```
It sends every file the Pi needs in one connection (one password prompt), fixes line endings and
checks a checksum of each file on the Pi. It prints `PUSH_OK` only if everything matches. Add
`--dry-run` to see the list first. If `ssh` does not work from PowerShell, fall back to `scp`
for these files: everything under `utils\` that the list in `scripts\push_to_pi.py` names, plus
`scripts\pi\*.py` and `scripts\pi\*.sh`.

## 5. Install and build **[Pi]** (long: use tmux so a dropped connection does not kill it)
```bash
sudo apt update
sudo apt install -y tmux python3-venv python3-pip ffmpeg
sudo apt install -y python3-picamera2 --no-install-recommends
tmux new -s cameo
cd ~/cameo
python3 -m venv --system-site-packages venv && source venv/bin/activate
pip install -r requirements-pi-llamacpp.txt
sed -i 's/\r$//' scripts/pi/*.sh            # harmless if already clean
bash scripts/pi/setup_llamacpp.sh           # builds llama-server + downloads ~280 MB of model files
```
The build takes a long time on a Pi 3 (expect 30+ minutes, using 1 compile job to
save memory). Detach with Ctrl+B then D; return with `tmux attach -t cameo`.
Success looks like: `ls ~/llama.cpp/build/bin/llama-server` exists and
`ls -lh ~/cameo/models` shows two `.gguf` files (about 175 MB and 104 MB).

## 6. Smoke test: camera + model together **[Pi]**
```bash
cd ~/cameo && source venv/bin/activate
bash scripts/pi/run_camera.sh --check
```
This starts llama-server (loading takes a while), then captures one frame, saves
`events_*/check.jpg`, and captions it. **Expected output:**
```
Camera: picamera2 (640x480)
Captured a 640x480 frame in ... ms -> .../check.jpg
Caption (NN.N s): <a sentence describing what the camera sees>
```
Write down the caption time: it is the most important number of the whole test.
Fetch `check.jpg` with the `scp` command it prints and confirm the caption matches.

## 6b. Reading and trusting the numbers
**1. Power first.** Run `vcgencmd get_throttled`. It must be `0x0`. Any other value means
the Pi is starved or overheating, and it slows the CPU, so the speed numbers are not
trustworthy. Common values: `0x50005` = under-voltage and throttled right now (weak
charger or thin/long cable); `0x50000` = it happened earlier but not now; `0x80008` =
too hot. Fix: a short, thick micro-USB cable and a plain 5 V charger rated 2.5 A (or at
least 2 A); avoid fast-charge adapters. The "has occurred" flags only clear on reboot, so
reboot after changing the supply, then re-check.

**2. Cold start vs steady state.** The first caption after loading includes reading the
model from the SD card. Measure properly:
```bash
LLAMACPP_THREADS=4 bash scripts/pi/run_camera.sh --check --check-repeat 3
```
Use the "steady-state" figure (runs 2 and 3) as your caption time. (4 threads uses all
cores, which is fine for this one-shot test; the live runner defaults to 3.)

**3. Memory while the model is running.** `ps` and `free` are only meaningful *during*
the run, because `run_camera.sh` stops llama-server when it exits. Open a second window:
```bash
bash scripts/pi/monitor.sh 5 check_run.csv      # Ctrl+C when the check is done
```
It logs temperature, throttle flags, llama-server memory (`llama_rss_mb`), free memory and
swap use. Keep the CSV for your report.

**4. What to expect.** The vision encoder reads a fixed 512x512 image (1024 image tokens),
which is roughly 230 GFLOP per caption. **Measured on one Pi 3:** about 129 s steady state
with 4 threads (132 s for the first caption, so cold start was only a few seconds) and
about 162 s with 3 threads while the power supply was under-voltage. That is about 4x
slower than my first rough estimate, so treat estimates with care and use measurements.
The event gate and presence detection run in milliseconds regardless, which is why the
runner captions in the background.

## 7. The live event test **[Pi] + [PC]**
The runner works in two stages with very different speeds:
* **Detection (milliseconds; measured on a Pi 3: about 37 ms per frame):** every frame goes
  through the event detector. Detected changes are grouped into **activities**: an
  **`ACTIVITY #n started`** line appears the moment the first change happens, the activity
  stays open while things keep moving (a person walking about produces a change every half
  second, so one walk is ONE activity, not a hundred events), and an **`ACTIVITY #n ended`**
  line appears after 3 seconds without change, with its duration, number of changes and peak
  strength.
* **Captioning (about 2 minutes per caption on a Pi 3):** when an activity ends, the *settled*
  scene is described by the model in the background (a **`CAPTION for activity #n`** line
  appears when it finishes). If activities pile up while one caption runs, all are logged;
  only the newest is described.

**7a. Real-time detection only (no model; start here).** No llama-server, almost no memory:
```bash
cd ~/cameo && source venv/bin/activate
bash scripts/pi/run_camera.sh --detect-only
```
Walk into view, move about, stand still, walk out. Expected:
```
[14:02:11] EVENT #1 at t=0.0s: baseline frame (watching started)  strength 1.0x  -> detect-only: no caption
[14:02:19] ACTIVITY #1 started at t=8.1s: scene change  strength 4.1x
[14:02:31] ACTIVITY #1 ended at t=20.3s: lasted 9.5 s, 19 changes, peak 12.0x; presence now: occupied  -> detect-only: no caption
```
Stop with Ctrl+C. **First, run it once on an EMPTY, still scene for 60 seconds while you stay out of
view: you should get only the baseline line.** If activities appear with nobody there, the camera
is seeing flicker, exposure drift or noise; send me `run_summary.json` and I will add an exposure
lock. Output folder `events_<time>/`: `activities.jsonl` (each activity), `detections.jsonl`
(every raw change), start/end snapshots, `timeline.md`, `run_summary.json`.

**7b. Detection plus captions.**
```bash
LLAMACPP_THREADS=4 bash scripts/pi/run_camera.sh
```
The first caption (the baseline frame) arrives about 2 minutes after the start; after that, one
description follows each activity once it ends. Leave it running for 10 minutes while you act
out scenarios.

**7c. Occupancy states: ENTERED / SEATED / EXITED.** Besides activities (episodes of movement),
the runner tracks whether someone is in view and what they are doing, and logs each change
instantly as a `STATE` line. For the sequence *walk in, sit on a chair, stay seated, stand up,
leave* expect something like this (times and numbers will differ):
```
[14:02:11] ACTIVITY #1 started at t=8.1s: movement or change detected  strength 4.1x
[14:02:12] STATE ENTERED (someone or something came into view)   (t=9.0s)
[14:02:19] STATE SEATED (stationary; silhouette 58% of its height while moving)   (t=16.1s)
[14:02:22] ACTIVITY #1 ended at t=11.5s: lasted 3.4 s, 7 changes, peak 12.0x; states: ENTERED -> SEATED; room now: occupied
   ... (nothing logged while you stay seated) ...
[14:03:48] ACTIVITY #2 started at t=96.5s: movement or change detected  strength 6.2x
[14:03:49] STATE GOT UP / MOVING AGAIN   (t=97.5s)
[14:03:54] STATE EXITED (room is empty again)   (t=102.1s)
[14:03:57] ACTIVITY #2 ended at t=100.4s: lasted 3.9 s, 8 changes, peak 9.0x; states: MOVING AGAIN -> EXITED; room now: empty
```
The activity lines are deliberately neutral ("movement or change detected"): the first change of an
activity says nothing reliable about WHAT happened, the `STATE` lines do. `timeline.md` and
`states.jsonl` list every state with how long it lasted, and the scene is described (by the model)
once when someone settles, not twice.

How the states are inferred (no object detector): the tracker keeps a background model of the EMPTY
room that it never updates while someone is present, so a person who sits still stays "present";
a change is "ENTERED" once something covers at least 2% of the picture for two frames; "STATIONARY"
once they have not moved for 4 s (`--still-seconds`); "SEATED" instead of "STATIONARY" when the
silhouette is at most 75% as tall as it was while they were moving (`--seated-ratio`);
"MOVING AGAIN" when they move again; "EXITED" when the room matches the empty background again
(or only a small still residue remains, such as a chair pulled out of place).

**What these states assume (read before trusting them):**
* **Keep the scene EMPTY and still for the first 3 seconds.** The background is learned from
  the first frames; if someone is already there, their later departure looks like an arrival.
* **SEATED is an inference from silhouette height, not recognition.** It compares the still
  silhouette with how tall it was while moving, so it needs the person to be seen moving first
  (otherwise the posture is reported as "not moving"), and it depends on the camera angle.
  Crouching, bending or a person partly out of frame can also read as "seated".
* **A lighting change while someone is present** can confuse the state (changes while the room is
  empty are handled and logged as `LIGHTING CHANGE`).
* **Anything large that changes counts**: a moved chair or a big pet looks like an occupant.
* It never recognises people or objects. Describing WHAT is there is the model's job.

**Detector speed.** Measure it on the Pi, with no camera or model needed:
```bash
python scripts/pi/bench_detector.py                # synthetic scene: enter, sit, leave
python scripts/pi/bench_detector.py --camera       # live frames
```
It prints the whole detector and its parts in milliseconds and PASS/FAIL against `--budget-ms 37`.
On a PC the detector went from 1.86 to 1.03 ms per frame with the states added; scaling the
Pi's earlier 36.6 ms by that ratio suggests about 20 ms, which is an estimate until you run it.

**Options.** `--quiet-seconds 5` (how long things must be still before an activity ends),
`--caption-at start|end|both` (when to describe it; `end` is the default and describes the
settled scene, `both` doubles the model work), `--verbose-events` (also print each individual
change), `--per-frame-events` (the old behaviour: every change is its own event),
`--interval 0.25` (faster reaction, a little more CPU), `--privacy` (no images written).

**Viewing it from the laptop.** Open a tunnel in a second window (in PuTTY: Connection > SSH >
Tunnels, source port 8000, destination `localhost:8000`, Add), then browse to
http://localhost:8000: the live frame, the activities as they start and end, and the captions.

**Scenarios** (act, then check the `ACTIVITY` lines; captions come later):

| # | Do this | Expected |
|---|---|---|
| 1 | Leave the scene empty for 60 s, out of view | The baseline line only, then **nothing** |
| 2 | Walk into view, move around, then stand still | One `ACTIVITY started`, then one `ended` about 3 s after you stop |
| 3 | Walk out of view | A new activity (the scene changed), ending 3 s later |
| 4 | Hold a phone or mug up at about 1 m | Usually an activity; very small objects may be missed |
| 5 | Switch the room light off, then on | One activity per change, not a burst |
| 6 | Wave continuously for 20 s | ONE long activity (not 40 events); captions lag behind but keep coming |
| 7 | Cover the lens with your hand | An activity (large change) |
| 8 | Leave it running for 10 minutes | Stable: no crash, `get_throttled` stays `0x0` |
| 9 | Walk in, sit on a chair for 30 s, stand up, leave (start with the room EMPTY) | `STATE ENTERED`, then `STATE SEATED`, then `STATE GOT UP / MOVING AGAIN`, then `STATE EXITED`: each exactly once, two activities |

**Limits to know about.** Frames are sampled every 0.5 s (`--interval`) and the detector waits at
least 0.35 s between changes, so something that lasts less than about a second can be missed.
Changes are measured against the previous change frame, so a slow gradual change (dawn light)
may not trigger anything. An activity is only described after it settles, so a person who keeps
moving is described only at the 60 s "still going" update (`--max-activity-seconds`).

While scenario 8 runs, in a second window: `bash scripts/pi/monitor.sh 5 live_run.csv`
(logs temperature, CPU clock, throttling, model memory and swap). Also:
```bash
sudo dmesg | grep -i -E "killed process|out of memory"    # should print nothing
```
Everything is saved in `events_<time>/`: `activities.jsonl`, `detections.jsonl`, start/end
snapshots, `events.jsonl` (every finished caption), `timeline.md` (a readable natural-language
log) and `run_summary.json` (detector speed, model work saved, mode). Add `--privacy` to write
**no images** and hide the live frame. By default the runner refuses a model server that is not
on this machine. What each number supports in your report: `NOVELTY_AND_CLAIMS.md`.
Old output folders can be deleted with `rm -rf ~/cameo/events_*` once you have what you need.

## 8. Time-lapse test **[Pi]**
Stop the runner first (Ctrl+C) so the CPU is free:
```bash
python scripts/pi/timelapse.py --out ~/tl_test --interval 5 --duration 60 --video
```
**[PC]** `scp youruser@cameopi.local:tl_test/timelapse.mp4 .` and play it. Also try
`--mode on_change --max-interval 30` while you move around.

## 9. Pass / fail record
Decide the thresholds before you start, then fill this in:

| Measure | Your threshold | Result |
|---|---|---|
| Caption time (section 6) | | |
| llama-server memory (RSS, MB) | under about 800 MB | |
| Throttling (`get_throttled`) | `0x0` | |
| Temperature during the 10-minute run | | |
| Out-of-memory messages in `dmesg` | none | |
| Scenarios 1-8 behave as expected | | |

Optional: compare quantizations with the server running:
`python scripts/13_check_gguf.py --name q8_0 --images ~/some_photos` (see `PI_SETUP.md`).

## 10. What to send me
`events_*/events.jsonl`, the output of section 6, `tail -50 llama-server.log`,
and the results of the commands in section 7 (temperature, throttling, memory).

## 11. Troubleshooting
| Symptom | Fix |
|---|---|
| `rpicam-hello --list-cameras` lists nothing | Power off, reseat the ribbon at the Pi (blue side toward Ethernet) and at the module; check `grep camera /boot/firmware/config.txt` shows `camera_auto_detect=1`; for an OV5647 module you can add `dtoverlay=ov5647`, then reboot |
| `No camera available: picamera2: No module named 'picamera2'` | `sudo apt install -y python3-picamera2 --no-install-recommends`, and create the venv with `--system-site-packages` |
| `Failed to acquire camera` / `Device or resource busy` | Another program holds the camera (a leftover `rpicam-*` command, the time-lapse tool, or a second runner); stop it |
| `Missing: .../llama-server` | The build did not finish; re-run `bash scripts/pi/setup_llamacpp.sh` (it resumes) |
| llama-server `Killed` / out of memory | Confirm 2 GB swap (`swapon --show`); close other programs; `free -m` |
| Wait for llama-server times out | Model still loading on a slow SD card; run `camera_events.py --ready-timeout 600`; read `llama-server.log` |
| Page at localhost:8000 does not load | The tunnel window must stay open; check the runner printed the status-page line |
| `bash\r: No such file or directory` | `sed -i 's/\r$//' scripts/pi/*.sh` |
| `get_throttled` is not `0x0` (e.g. `0x50005`) | Power supply or cable too weak (or overheating): see section 6b; fix before measuring speed |
| Captions are very slow | Expected on a Pi 3, but first check `get_throttled`; then use `--check-repeat 3` for the steady-state time; try `LLAMACPP_THREADS=4` |
| Repeated captions in an empty room | Flickering lights or auto-exposure: scenario 5; raise `FRAME_CHANGED_PIXEL_THRESHOLD` in `utils/video_pipeline.py` |
