# Changes: camera event detection + INT8 captions

## Event detection (utils/video_pipeline.py, webapp/templates/index.html)
- `FRAME_CHANGED_PIXEL_THRESHOLD` 0.10 -> 0.03 and per-pixel level 32 -> 24
  (new `PIXEL_CHANGE_LEVEL`), plus a light blur (`GATE_BLUR_RADIUS`) on the
  64x64 gate image to suppress sensor noise. Objects covering ~2-6% of the
  frame now trigger; before, anything under ~7.5% was ignored.
- Reference / last-sampled frames are no longer blurred twice (`_as_gate_image`).
- The caption-feedback loop no longer learns from the "could not produce a
  reliable caption" fallback, and the learned threshold is capped at 1.25
  (was 1.8) via `LEARNED_THRESHOLD_MAX`.
- Cooldown uses frame *capture* time when the client sends it, so frames queued
  while the VLM was busy are not rejected as "cooldown" when replayed. The
  heartbeat still uses wall-clock time (no heartbeat chains from stale frames).
- Browser queue: on overflow the middle of the queue is thinned instead of
  dropping the oldest frame (the one nearest the event).

## INT8 captions (utils/quantization.py, webapp/app.py, scripts/02, scripts/08)
- New `quantize_text_decoder()`: only the text decoder's Linear layers are
  quantized; vision encoder, connector and lm_head stay FP32. Used by the app
  and by scripts 02 and 08.
- `is_caption()` accepts 2-word captions ("Empty room.", "A white wall.").
- When the fallback is used, the raw model output is logged (app.logger).
- Processor loaded with `do_image_splitting=False` (fewer image tokens, much
  lower latency). Set `CAMEO_IMAGE_SPLITTING=1` to restore old behaviour.
- INT8 input resolution 384 -> 512 to match the FP32 baseline.

## New
- `scripts/11_diagnose_int8.py`: prints RAW outputs of FP32 / old INT8 / new INT8.
- Tests: noise immunity, small-object detection, no threshold creep on the
  fallback caption, threshold cap, capture-time cooldown, no heartbeat chain.
  One existing test used a +27 brightness jump as its "low-value" frame; it
  only qualified because 27 < the old 32-level cutoff, so it now uses +18.

## You must do after applying
1. Delete the old `results/quantized_model.pt`, `pruned_model.pt`,
   `optimized_model.pt` (they were saved with ALL Linear layers quantized), then
   re-run `scripts/02_quantize_dynamic.py` and `scripts/08_combine_optimized.py`
   (or just delete `quantized_model.pt`; the app rebuilds INT8 at startup).
2. Re-run the benchmarks - results/*.json describe the old models and the old
   (image-splitting) latency, and the model selector reads them.

## llama.cpp / GGUF backend for 1 GB devices (second round)
- `utils/llamacpp_backend.py`: HTTP client for llama.cpp's `llama-server`
  (OpenAI-compatible, image sent as base64 JPEG, <= 512 px).
- `webapp/app.py`: `CAMEO_BACKEND=llamacpp` switches inference to that client.
  PyTorch is now optional (`torch = None` if missing) and transformers is never
  imported on this path, so the Pi needs only flask / pillow / psutil.
  All variant keys alias the one GGUF model; selection is forced to it.
  Thread count is now `min(8, cpu_count)` instead of a hard-coded 8.
- `scripts/pi/setup_llamacpp.sh`, `scripts/pi/run_pi.sh`, `PI_SETUP.md`,
  `requirements-pi-llamacpp.txt`.
- `tests/test_llamacpp_backend.py` (fake llama-server).

## Third round: consistent benchmarks, SmolVLM2, presence, time-lapse
- **Selector data bug fixed.** `isolated_footprint_mb` was read in five places
  but never written, so the selector used footprints measured in a process that
  had already loaded other models (INT8 appeared to need 1,846 MB vs FP32's
  1,277 MB). New `scripts/12_benchmark_variants.py` measures every variant in a
  fresh process and writes it, using the app's own prompt/cleanup, image
  splitting off, normalised-token BLEU, per-image latency stats, a peak-RSS
  sampler and `invalid_caption_rate`. Support code: `utils/benchmark_protocol.py`.
- `utils/captioning.py`: prompts, `clean_caption`, `is_caption` shared by the app
  and the benchmark (so they cannot drift).
- **SmolVLM2 in the app**: `smolvlm2_baseline` / `smolvlm2_quantized` in
  `MODEL_INFO`, per-family processor cache, loaders, UI dropdown entries.
  The selector already knew these keys; the app did not (would have been a 500).
- Selector/app INT8 resolution unified at 512 (the selector profile used to
  override the app's value with 384 in auto mode).
- `scripts/06_benchmark.py` includes SmolVLM2 and the new columns.
- **Presence detection** (`utils/presence.py`): background model, hysteresis,
  enter/leave events, lighting-change reset; wired into `VideoSession`. A
  presence event triggers a caption only if nothing captioned that change yet
  (no double captions), and discards the near-duplicate recovery buffer.
  Exposed as `presence` in `/api/video/frame` responses.
- **Time-lapse** (`utils/timelapse.py`, `scripts/pi/timelapse.py`): interval or
  change-triggered, disk guard, resumable, MP4 (ffmpeg) / GIF output.
- Tests: 96 total (new: presence, captioning, benchmark protocol, time-lapse,
  model families).
- Not implemented: object detection/tracking; decoupling the gate from the VLM.

## Fourth round: fixes from the first real benchmark run
- `requirements.txt`: added `datasets` (imported by utils/data.py, never listed).
- `scripts/12_benchmark_variants.py`: preflight dependency check before any slow
  work; the summary no longer crashes on stale old-format results (it flags them);
  exits non-zero and lists failed variants; reuses saved INT8 weights only when a
  marker file says they were built by the current recipe (`--rebuild` forces).
- **INT8 scope option** (`utils/quantization.quantize_model`, `--int8-scope`,
  `CAMEO_INT8_SCOPE`): `text` (default) or `text+vision` (smaller; lm_head stays
  FP32). Text-only INT8 measured 675 MB on the real model vs 330 MB for the old
  all-layer INT8, so the diagnostic now compares all options.
- Tests: 115 pass (+3 real-PyTorch quantization tests that run on a machine with
  PyTorch, including name-based `quantize_dynamic` on a toy model).

## Fifth round: GGUF choice
- `scripts/13_check_gguf.py`: caption quality (invalid rate, BLEU on the Flickr30k
  subset or your own photos), latency and llama-server peak memory for any GGUF.
- `scripts/pi/*.sh`: `GGUF_REPO`, `MODEL_FILE`, `MMPROJ_FILE` overrides.
- `PI_SETUP.md`: size/quality table for the GGUF pairs; `PeakRSSSampler(pid=...)`.

## Sixth round: Pi camera module support
- `utils/cameras.py` (shared by the time-lapse tool and the runner): Picamera2
  (continuous preview stream), rpicam-still fallback, synthetic camera.
- **`scripts/pi/camera_events.py` + `utils/event_runner.py`**: reads the Pi camera
  module directly (the web app only sees the browser's webcam), runs the same gate
  and presence logic, and captions events through llama-server in a BACKGROUND
  thread. The gate keeps sampling while a caption runs; the newest event waits in
  a one-slot queue; a queued event whose state the finished caption already
  describes is dropped (`VideoSession.is_change_from_reference`). Saves
  `event_NNNN.jpg` + `events.jsonl` and serves a status page (port 8000).
  `--check` tests camera + model once.
- `scripts/pi/run_camera.sh`: starts llama-server (3 threads) + the runner.
- `PI_TEST_GUIDE.md`: step-by-step Pi 3 + camera test plan.
- Correction: presence detection does not see objects the frame-difference gate
  misses (both fail below about 1.5% of the frame). Its value is stable
  enter/leave events, not extra sensitivity.
- Fixed: the runner CLI created an empty output folder before checking that the
  server was reachable.
- Tests: 141 pass by the end of the seventh round (+3 PyTorch-only tests that are
  skipped without PyTorch).

## Seventh round: no-Pi-access options
- `utils/cameras.WebcamCamera` + `camera_events.py --source webcam`: run the whole
  camera pipeline on a laptop with its real webcam (OpenCV; added to requirements.txt).
- `PC_REHEARSAL.md`, `PI_SSH_TROUBLESHOOTING.md` (decision table by exact SSH error).

## Eighth round: lessons from the user's Gemini troubleshooting log
- `scripts/pi/find_pi.py`: finds Raspberry Pis on the LAN by MAC prefix, reports
  whether SSH is open, flags private/random MACs (phones), and has a before/after
  compare mode. Tested against the real `arp -a` output from the log.
- `PI_SSH_TROUBLESHOOTING.md` section 0: verify the IP is the Pi before debugging SSH;
  console-cable warning; Samsung hotspot checklist; Lite 64-bit.
- Tests: 153 pass (+3 PyTorch-only skipped).

## Ninth round: simulation-only path
- `scripts/14_simulated_pi_report.py` -> `results/pi_simulation_report.md`: memory fit of
  every measured model against a simulated 1 GB Pi (stated OS reserve), the selector's
  choice per priority, PC-measured quality/speed, and a limitations section; every
  number labelled measured-on-PC or simulated; flags old (contaminated) results.
- `SIMULATION_ONLY_PLAN.md`: end-to-end steps and honest report wording with no Pi.
- Tests: 162 pass (+3 PyTorch-only skipped).

## Tenth round: first successful Pi login
- The user's Pi runs 32-bit Raspberry Pi OS (armv7l, Debian 13 trixie). Guide updated: swap on
  trixie is `rpi-swap` (`/etc/rpi/swap.conf`), not `dphys-swapfile`; recommendation to re-flash
  64-bit Lite because 32-bit ARM llama.cpp builds have had recent compile failures.

## Eleventh round: first real Pi results (user's Pi 3)
- Real result: ov5647 camera detected, 20 ms capture, correct caption, but 161.8 s for the first
  caption with `get_throttled=0x50005` (under-voltage + throttled). Added guidance (PI_TEST_GUIDE
  6b), `camera_events.py --check-repeat N` (cold start vs steady state) and `scripts/pi/monitor.sh`
  (CSV log of temp / throttling / llama-server RSS / memory / swap).
- Tests: 163 pass (+3 PyTorch-only skipped).

## Twelfth round: steady-state result
- Measured on the user's Pi 3 (4 threads): 129.4 s steady-state caption (132.0 s first), vs 161.8 s
  with 3 threads under under-voltage. Cold start is negligible; compute dominates. Captions varied
  a lot between consecutive frames (needs a look at the saved images). `monitor.sh` now also logs
  the CPU clock (`arm_mhz`).

## Thirteenth round: instant event detection on the Pi camera
- `utils/event_runner.py` restructured: DETECTION and CAPTIONING are separate stages. Every event is
  detected, logged (`EVENT #n`), snapshotted and written to `detections.jsonl` instantly, and the
  detector's reference advances right away so later changes are separate events. Captions run in a
  one-slot background queue (newest event wins) and are logged as `CAPTION for event #n`. The status
  page has two tables (instant events / later captions) and `/detections.json`.
- `--detect-only` (and `run_camera.sh --detect-only`): real-time detection with no model, no
  llama-server, almost no memory.
- Found while testing: events shorter than the detector's cooldown (0.35 s) plus the 0.5 s sampling
  interval can be missed; documented in PI_TEST_GUIDE section 7.
- Removed the "already captioned" re-check from the runner (no longer needed); stats keys renamed
  (`events_detected`, `events_not_captioned_because_busy`).
- Tests: 167 pass (+3 PyTorch-only skipped).

## Fourteenth round: making the project's claims checkable
- `NOVELTY_AND_CLAIMS.md`: which model runs where (the Pi runs a pre-built Q8_0 GGUF, not the
  PyTorch INT8 model), related work (Frigate GenAI, LLM Vision: the concept is not new; the
  contribution is the 1 GB Pi 3 realization + measured evaluation), claim-by-claim evidence table,
  evidence checklist and a defensible statement.
- Local-only guard (`LlamaCppClient(require_local=True)`; `--allow-remote-model` to override) and a
  test that records every socket connection of a full run.
- `--privacy` mode: no images on disk, live frame never kept or served.
- `run_summary.json` (detector ms, model calls avoided, model busy fraction) and `timeline.md`.
- Tests: 183 pass (+3 PyTorch-only skipped).

## Fifteenth round: reliable updates to the Pi
- The user's Pi was running OLD copies of `run_camera.sh` and `camera_events.py` (error
  `unrecognized arguments: --detect-only`, llama-server started anyway). New
  `scripts/push_to_pi.py`: sends all 13 Pi-side files in ONE ssh connection as an in-memory tar,
  converts to Unix line endings, and verifies SHA-256 checksums on the Pi (`PUSH_OK`). A test checks
  the push list covers the full import closure of the Pi scripts so a new dependency cannot be forgotten.
- Tests: 194 pass (+3 PyTorch-only skipped).

## Sixteenth round: activity episodes (from the first real detect-only run on the Pi)
- Real result: detector 36.6 ms mean / 41 ms max per frame on the user's Pi 3; but 100 per-frame
  events in a minute of movement (then none for 38 s of stillness) is not usable output.
- `ActivityTracker`: consecutive changes are grouped into ONE activity (`ACTIVITY #n started` instantly,
  `ended` after `--quiet-seconds` of stillness with duration / changes / peak, `still going` update every
  `--max-activity-seconds`). The SETTLED scene is described once per activity (`--caption-at
  end|start|both`). Raw per-frame changes are still kept in `detections.jsonl`; only start/end images
  are saved (not one per change). `activities.jsonl`, grouped `timeline.md`. `--per-frame-events`
  restores the old behaviour; `--verbose-events` prints each change.
- Tests: 212 pass (+3 PyTorch-only skipped).

## Seventeenth round: occupancy states (ENTERED / STATIONARY-SEATED / EXITED)
- Bug found: the old presence tracker treated any change covering more than 60% of the frame as a
  lighting change and forgot the occupant. Result on the reported sequence: `entered`, then
  `background_reset` twice, then a second (false) `entered` while the person walked OUT, and no
  `stationary` or `left`. Reproduced before fixing.
- `utils/presence.py` rewritten as an occupancy state machine: persistent empty-room background (frozen
  while occupied), motion vs foreground, silhouette height from row projections, lighting change only
  when a uniform offset explains the whole difference on two still frames, residue rule relative to the
  settled occupant's silhouette. Events: entered / stationary (posture seated|upright|unknown) /
  moving_again / left / background_reset. Public keys kept; new keys activity, posture, motion_fraction,
  height_fraction.
- Runner: instant `STATE` lines, `states.jsonl`, an occupancy table in `timeline.md`; activity lines are
  now neutral (the first change says nothing about WHAT happened); each activity lists the states in it;
  a scene already described is not described again (`descriptions_skipped_as_unchanged`); warning if
  `--quiet-seconds` < 1 s. New options `--still-seconds`, `--seated-ratio`.
- Latency: the tracker no longer uses per-pixel Python loops and the frame is pre-shrunk with a fast
  box reduce (one shared `prepare_gate_image`, <= ~4 gray levels different at sharp edges). Whole
  detector on a PC, same frames, same run: 1.86 ms -> 1.03 ms. `scripts/pi/bench_detector.py` measures it
  on the Pi (PASS/FAIL against 37 ms). The Pi figure is an estimate (~20 ms) until measured.
- Tests: 255 pass (+3 PyTorch-only skipped).

## Eighteenth round: evidence-based review pack
- Added a Review Pack page with Markdown and JSON downloads generated from the local benchmark result files.
- The report calculates baseline-relative size, latency, and BLEU-4 comparisons; missing/non-finite values stay unavailable.
- Report provenance distinguishes report time from benchmark time and current server resources from historical benchmark hardware; it documents simulation and Pi GGUF limitations.
- Replaced the model-comparison page's hard-coded headline metrics with values calculated from currently available profiles.
- Updated the Windows run guide and novelty sequence with the new review flow.
- Validation: 260 project tests passed; 2 existing Pi-push tests fail on Windows because their mocked remote runner invokes Bash with native Windows temporary paths. Review-report and related video API tests: 12 passed.

## Nineteenth round: annotated event-gate calibration
- Added `scripts/calibrate_event_gate.py`, which sweeps the production frame/presence/audio gate without loading a VLM, matches inferences one-to-one to exhaustive event annotations, and reports recall, false-positive calls, estimated calls/minute, and gate CPU time.
- Added Pareto-frontier reporting, a recall/call-rate constrained initial-threshold recommendation, and optional separate held-out clip evaluation.
- Added a validated video-sensitivity slider; the chosen threshold initializes live/uploaded-video sessions while the existing caption-feedback adaptation continues.
- Added `report/RESEARCH_GAP_AND_EVENT_CALIBRATION.md` with a source-based comparison, bounded gap statement, evaluation protocol, and citations; updated the README and novelty/run guide with the research contribution and honest limits.
- Validation: 39 focused calibration/video tests passed; the latest full suite had 269 passing and 2 failures in existing Pi-push tests because the Bash mock cannot operate on native Windows temporary paths. The CLI completed an end-to-end calibration on temporary synthetic calibration/holdout clips.

## Twentieth round: uploaded model compression
- Added a Model Compressor workspace page and background API for local Hugging Face model ZIP uploads, status polling, and downloadable artifacts.
- Restricted imports to local, built-in Transformers architectures with safetensors weights; ZIP path traversal, pickle weights, custom Python code, and oversized archives are rejected.
- Added conservative text-decoder Linear selection, dynamic INT8 export to a tensor-only safetensors bundle, an included reload helper, and optional L1 pruning. Caption/task quality is explicitly not measured.
- Updated setup, run, and novelty documentation with supported inputs, limits, and validation caveats.
- Validation: 22 focused compression/video API tests passed; the full suite had 280 passing and the same 2 Windows Bash-mock failures in the existing Pi-push tests. Python compilation and embedded JavaScript syntax checks passed.
