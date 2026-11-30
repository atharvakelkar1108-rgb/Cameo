# Project claims: what is supported, what is not, and how to say it

## 1. Which model runs where (important for honest reporting)
| Where | What runs | Where it comes from |
|---|---|---|
| **PC** (compression study) | SmolVLM-256M in PyTorch: FP32, dynamic INT8 (text decoder; your `quantized_model.pt`), pruned, pruned+INT8; SmolVLM2-256M | Your scripts (`01`, `02`, `04`, `08`, `12`) |
| **Raspberry Pi 3** | **A pre-built Q8_0 GGUF of SmolVLM-256M-Instruct** (about 175 MB) plus its Q8_0 vision projector (about 104 MB), run by llama.cpp | Downloaded from the `ggml-org` repository on Hugging Face by `setup_llamacpp.sh`; **not** produced by your scripts |

So the Pi does **not** run your quantized INT8 model. Both are 8-bit weight quantizations
of the same base model, but they are different formats and different runtimes, and
llama.cpp cannot load your PyTorch `.pt` files (pruned or INT8).

How to report it: "the compression study was carried out in PyTorch on a PC; deployment to
the Pi uses an 8-bit (Q8_0) GGUF build of the same model in llama.cpp."
If you want the Pi model to be *yours*, you can convert and quantize the Hugging Face
checkpoint yourself with llama.cpp's own tools (its `convert_hf_to_gguf.py` and
`llama-quantize`, including the vision-projector export). I have not tested that
conversion; ask me if you want a script for it.

## 2. Related work: be careful with the word "novel"
The general ideas of event-triggered VLM analysis and adaptive video-frame selection are
established. Frigate provides local camera event handling and GenAI descriptions/review
summaries; Home Assistant LLM Vision analyzes camera feeds and Frigate events and keeps an
event timeline. Research includes uncertainty-aware edge/cloud VLM gating (MemoVAD),
edge-selected clips for backend VLM analysis (GHR-VLM), adaptive iterative frame selection
for VideoQA (A.I.R.), and learned adaptive frame sampling (VideoBrain). These projects and
papers have different workloads and hardware, but they rule out a defensible claim that
CAMEO invented event-triggered VLMs, event summaries, or adaptive frame selection.

The narrower gap identified in this project was the lack of a built-in way to select the
initial threshold of CAMEO's own resource-constrained event gate against an explicit
event-recall/call-rate target, then evaluate the choice on separate clips. This project now
includes an offline, model-free calibration and held-out evaluation workflow. This is an
engineering and evaluation contribution; do not describe the threshold sweep as a new
algorithm or claim that no other system has ever calibrated a trigger.

Research comparison and citations: [Research gap and event calibration](report/RESEARCH_GAP_AND_EVENT_CALIBRATION.md).
Primary sources: [Frigate](https://github.com/blakeblackshear/frigate),
[Home Assistant LLM Vision](https://github.com/valentinfrlch/ha-llmvision),
[MemoVAD](https://arxiv.org/abs/2606.07669),
[GHR-VLM](https://arxiv.org/abs/2607.13569),
[A.I.R.](https://arxiv.org/abs/2510.04428), and
[VideoBrain](https://arxiv.org/abs/2602.04094).

What you **can** defend is the realization under hard limits, backed by your own
measurements: a 256M-parameter multimodal model on a 1 GB, CPU-only Raspberry Pi 3, with
the model invoked only on detected events, on-device privacy that the code enforces, and a
measured compression and resource-aware model-selection study. Separately, report the
calibration workflow as an offline method for choosing the gate's initial operating point;
it does not improve caption semantics or prove a threshold generalizes beyond the tested
clips.

## 3. Claim by claim
| Your wording | What the system really does | Evidence | Status | Safer wording |
|---|---|---|---|---|
| "event-driven" | A frame-difference gate and a presence detector decide when to run the model | `utils/video_pipeline.py`, `utils/presence.py`; tests | Implemented; tested with a fake camera and model. **Run the live test** (`PI_TEST_GUIDE.md` section 7) | keep |
| "only when meaningful changes ... are detected" | It detects *pixel change and presence*, not semantic importance (a shadow can trigger it). Consecutive changes are grouped into one *activity* (default: it ends after 3 s without change) and the model describes the settled scene once per activity, not once per change | tests; `run_summary.json` | Implemented | "only when a change or presence event is detected" |
| "visual scene understanding" | One-sentence caption of the event frame by a 256M model; captions can be wrong (see your earlier outputs) | `events.jsonl` | Works; **quality unverified** (check captions against the saved images) | "scene description" |
| "natural-language event summaries" | One description per captioned event, plus a chronological `timeline.md`. It is not a summary across events | `timeline.md` | Implemented | "natural-language event descriptions and an event timeline" |
| "on-device ... without any cloud inference" | The model server must be on localhost (the runner refuses otherwise unless `--allow-remote-model`); a test records every connection of a full run and asserts all are to this machine | `LocalOnlyGuardTests`, `test_a_full_run_opens_no_connection_except_to_this_machine` | **Enforced and tested** (model files are downloaded once at setup, which needs internet) | keep; mention the one-time download |
| "privacy-preserving" | Data never leaves the device. `--privacy` writes **no images to disk** and never shows the live frame (text only). By default event snapshots are saved to the SD card | `ClaimsEvidenceTests` | Implemented | "privacy-by-design: all processing on the device; optional mode stores no images" (do not claim formal privacy guarantees) |
| "infers entering, staying and leaving" (not in your original wording; add it) | An occupancy state machine reports ENTERED, STATIONARY or SEATED, MOVING AGAIN and EXITED from the size and motion of the changing region, with no object detector; "seated" is inferred from silhouette height only | `tests/test_occupancy.py`, `states.jsonl`, `timeline.md` | Implemented and tested with synthetic silhouettes; **verify on the Pi with scenario 9** | "infers entered / stationary / exited states without a neural detector" (do not say it recognises people or chairs) |
| "low-cost Raspberry Pi 3 (1 GB RAM)" | Runs end to end. Measured caption time about **129 s** (steady state, 4 threads, while the power supply was under-voltage). **Model memory not yet measured** | `monitor.sh` CSV (to collect) | Partly measured | state the latency honestly, e.g. "events detected in milliseconds, descriptions within about two minutes" |
| "calibrated event gate" | `scripts/calibrate_event_gate.py` sweeps the production gate's initial threshold on exhaustively timestamped manifests, reports event/call-rate tradeoffs, and optionally compares the selected threshold with the default on a disjoint holdout; it does not call a VLM | `tests/test_event_gate_calibration.py`; generated JSON report | Implemented; meaningful generalization still requires real, disjoint annotated clips | "selected an initial gate threshold on calibration clips and evaluated it on separate held-out clips" (include the dataset, matching tolerance, recall, and calls/minute) |
| "automatic uploaded-model compression" | A local ZIP with built-in Transformers architecture, processor files, and safetensors is loaded without remote code; clearly named text-decoder Linear layers receive dynamic INT8, with optional L1 pruning; output is a custom safetensors bundle with its loader | `utils/model_compression.py`, `utils/compressed_model_bundle.py`, `tests/test_model_compression.py` | Implemented for Transformers-compatible models whose text layers can be identified; task quality and universal architecture compatibility are unverified | "compresses supported local Transformers multimodal bundles and provides a reload helper; evaluate quality and size for each model" |

## 4. Evidence to collect on the Pi (this is what turns claims into results)
1. Fix the power supply, reboot, confirm `vcgencmd get_throttled` prints `0x0`.
2. **Detection speed:** `bash scripts/pi/run_camera.sh --detect-only` for 10 minutes while you act out the
   scenarios; keep `events_*/run_summary.json` (`detector_ms_mean`, `detector_ms_max`, `activities`,
   `events_detected`). **Measured on your Pi 3:** `detector_ms_mean` 36.6 ms, max 41.0 ms per frame (a 60 s
   burst of movement produced 100 raw changes; with activity grouping those are reported as one activity).
   Run `python scripts/pi/bench_detector.py` on the Pi for the detector latency including the occupancy
   states (PC: 1.86 ms before, 1.03 ms after; the Pi figure is not measured yet).
   Also run the 60 s empty-scene test (`PI_TEST_GUIDE.md` 7a) and report how many activities appear: that is
   your false-alarm rate.
3. **Caption speed:** `LLAMACPP_THREADS=4 bash scripts/pi/run_camera.sh --check --check-repeat 3`.
4. **Model work saved:** a 10-minute run with captions; `run_summary.json` gives
   `reduction_vs_every_sample_pct` and `model_busy_fraction` (share of time the model was working).
5. **Memory, clock, throttling:** `bash scripts/pi/monitor.sh 5 run.csv` in a second window
   (`llama_rss_mb` is the model's real memory).
6. **Privacy:** run with `--privacy` and show the output folder contains no images; run
   `python -m pytest tests/test_event_runner.py -k Claims -q`.
7. **Caption accuracy:** compare a sample of event captions with their snapshots and report
   how many were correct (a small table is enough).

## 5. Suggested statement
> An event-driven, on-device edge-AI system for the Raspberry Pi 3 (1 GB RAM). A lightweight
> detector watches the camera continuously and runs a 256M-parameter multimodal model to
> produce natural-language event descriptions only when a change or presence event is
> detected. All inference stays on the device, with no cloud inference, and an optional
> privacy mode stores no images.

**Do not claim:** that this is the first such system; that the calibration sweep is a new
algorithm or proves cross-scene generalization; real-time captions on the Pi 3; semantic
"meaningful" filtering; abstractive "summaries"; or that the Pi runs your PyTorch INT8 model.
