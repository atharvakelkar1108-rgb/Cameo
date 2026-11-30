#!/usr/bin/env python3
"""Watch the Raspberry Pi camera and caption events with llama-server.

Start llama-server first (bash scripts/pi/run_camera.sh does both). Examples,
from the project root:

    python scripts/pi/camera_events.py --detect-only      # instant event detection, no model
    python scripts/pi/camera_events.py --check            # test camera + server once
    python scripts/pi/camera_events.py                    # run until Ctrl+C
    python scripts/pi/camera_events.py --duration 300     # run for 5 minutes
    python scripts/pi/camera_events.py --source synthetic # no camera: moving square

While it runs, open the status page from your laptop:
    ssh -L 8000:localhost:8000 <user>@<pi>      then      http://localhost:8000

Everything is saved in --out (default events_<time>/): event_0001.jpg ... and
events.jsonl (one JSON object per caption).
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.cameras import make_camera  # noqa: E402
from utils.captioning import CAPTION_PROMPT, clean_caption  # noqa: E402
from utils.event_runner import EventRunner, ViewerState, make_viewer_server  # noqa: E402
from utils.llamacpp_backend import LlamaCppClient, LlamaCppError  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server address")
    p.add_argument("--source", choices=["auto", "picamera2", "rpicam", "webcam", "synthetic"],
                   default="auto", help="webcam = laptop/USB camera via OpenCV (for PC rehearsal)")
    p.add_argument("--webcam-index", type=int, default=0, help="which webcam (0 = first)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--interval", type=float, default=0.5, help="seconds between frames")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    p.add_argument("--out", default=None, help="output folder (default events_<time>)")
    p.add_argument("--viewer-port", type=int, default=8000, help="0 disables the status page")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--heartbeat-captions", action="store_true",
                   help="also caption periodically when idle (more load)")
    p.add_argument("--no-presence-infer", action="store_true",
                   help="report presence but do not caption on enter/leave")
    p.add_argument("--ready-timeout", type=float, default=180,
                   help="seconds to wait for llama-server to finish loading")
    p.add_argument("--per-frame-events", action="store_true",
                   help="log every detected change as its own event (noisy during continuous "
                        "motion). Default: group continuous changes into one ACTIVITY")
    p.add_argument("--quiet-seconds", type=float, default=3.0,
                   help="an activity ends after this many seconds without any change (default 3)")
    p.add_argument("--max-activity-seconds", type=float, default=60.0,
                   help="describe the scene at least this often during a very long activity")
    p.add_argument("--caption-at", choices=["end", "start", "both"], default="end",
                   help="when to describe an activity: when it settles (default), when it "
                        "starts, or both (more model work)")
    p.add_argument("--still-seconds", type=float, default=4.0,
                   help="how long an occupant must stay still before STATIONARY/SEATED is "
                        "reported (default 4)")
    p.add_argument("--seated-ratio", type=float, default=0.75,
                   help="SEATED when the still silhouette is at most this fraction of its "
                        "height while moving (default 0.75; lower = stricter)")
    p.add_argument("--verbose-events", action="store_true",
                   help="also print every individual detected change inside an activity")
    p.add_argument("--privacy", action="store_true",
                   help="privacy mode: write NO images to disk and never show the live "
                        "frame; only text (events, descriptions, timeline) is kept")
    p.add_argument("--allow-remote-model", action="store_true",
                   help="allow a model server that is NOT on this machine (off by default: "
                        "on-device mode refuses to send images anywhere else)")
    p.add_argument("--detect-only", action="store_true",
                   help="real-time event detection only: no model, no llama-server, "
                        "no captions (instant and very light)")
    p.add_argument("--check", action="store_true",
                   help="capture a frame, caption it, print timings, and exit")
    p.add_argument("--check-repeat", type=int, default=1,
                   help="with --check: caption N frames. The first caption includes a "
                        "cold start (loading model pages from the SD card), so use 3 to "
                        "see the steady-state time")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out or f"events_{datetime.now():%Y%m%d_%H%M%S}")

    if args.detect_only and args.check:
        sys.exit("--check tests the caption model; it cannot be combined with --detect-only.")
    client = None
    if not args.detect_only:
        try:
            client = LlamaCppClient(args.url, require_local=not args.allow_remote_model)
        except LlamaCppError as error:
            sys.exit(str(error))
        print(f"Waiting for llama-server at {args.url} ...")
        try:
            client.wait_until_ready(timeout=args.ready_timeout)
        except LlamaCppError as error:
            sys.exit(f"{error}\nStart it first: bash scripts/pi/run_camera.sh "
                     "(or use --detect-only to run without the model)")

    camera = make_camera(args.source, args.width, args.height, continuous=True,
                         webcam_index=args.webcam_index)
    print(f"Camera: {camera.name} ({args.width}x{args.height})")
    out.mkdir(parents=True, exist_ok=True)   # only once the server and camera work
    try:
        if args.check:
            return check(camera, client, out, args)
        state = ViewerState(show_frame=not args.privacy)
        server = (make_viewer_server(state, port=args.viewer_port)
                  if args.viewer_port else None)
        if server:
            print(f"Status page: http://localhost:{args.viewer_port} "
                  f"(from your laptop: ssh -L {args.viewer_port}:localhost:{args.viewer_port} <user>@<pi>)")
        grouping = ("per-frame events" if args.per_frame_events else
                    f"changes are grouped into ACTIVITIES (an activity ends after "
                    f"{args.quiet_seconds:g} s without change)")
        mode = ((f"DETECT-ONLY (no model); {grouping}") if args.detect_only else
                f"{grouping}; started/ended are logged INSTANTLY, descriptions follow later "
                f"in the background (describing at activity {args.caption_at})")
        print(f"Mode: {mode}")
        print("Privacy: inference stays on this device"
              + (" (detect-only: no model at all)" if args.detect_only else f" (model server: {args.url})")
              + ("; PRIVACY MODE: no images are written to disk and the live frame is hidden."
                 if args.privacy else "; event snapshots are saved to disk (use --privacy to disable)."))
        print(f"Saving to {out}/   Ctrl+C to stop.\n")
        runner = EventRunner(
            camera, client, out_dir=out, sample_interval=args.interval,
            heartbeat_captions=args.heartbeat_captions,
            presence_infer=not args.no_presence_infer,
            max_new_tokens=args.max_new_tokens, viewer=state,
            save_snapshots=not args.privacy,
            group_activity=not args.per_frame_events,
            quiet_seconds=args.quiet_seconds,
            max_activity_seconds=args.max_activity_seconds,
            caption_at=args.caption_at,
            verbose_events=args.verbose_events,
            presence_kwargs={"still_seconds": args.still_seconds,
                             "seated_ratio": args.seated_ratio},
        )
        stats = runner.run(duration=args.duration)
        print("\nDone:", stats)
        print(f"Saved {out}/run_summary.json, {out}/timeline.md, {out}/states.jsonl and {out}/activities.jsonl")
        return stats
    finally:
        camera.close()


def check(camera, client, out, args):
    """Test of camera + model, with timings. Repeat to see steady-state speed."""
    runs = []
    for number in range(1, max(1, args.check_repeat) + 1):
        started = time.perf_counter()
        frame = camera.capture()
        capture_ms = (time.perf_counter() - started) * 1000
        name = "check.jpg" if args.check_repeat <= 1 else f"check_{number}.jpg"
        if args.privacy:
            where = "(not saved: privacy mode)"
        else:
            frame.save(out / name, quality=90)
            where = f"-> {out / name}"
        print(f"[{number}] captured a {frame.width}x{frame.height} frame in "
              f"{capture_ms:.0f} ms {where}")
        started = time.perf_counter()
        raw = client.generate_text(frame, CAPTION_PROMPT, args.max_new_tokens)
        caption_s = time.perf_counter() - started
        cold = "  (first caption: includes cold start)" if number == 1 and args.check_repeat > 1 else ""
        print(f"[{number}] caption took {caption_s:.1f} s{cold}: {clean_caption(raw)}")
        runs.append({"capture_ms": capture_ms, "caption_s": caption_s})
    if len(runs) > 1:
        steady = [r["caption_s"] for r in runs[1:]]
        print(f"\nSteady-state caption time (runs 2..{len(runs)}): "
              f"mean {sum(steady) / len(steady):.1f} s")
    print("\nIf the captions describe what the camera sees, the camera and the model "
          "both work.")
    if not args.privacy:
        print("View a saved image with:\n"
              f"    scp <user>@<pi>:{(out / name).resolve()} .")
    result = dict(runs[0])
    result["runs"] = runs
    return result


if __name__ == "__main__":
    main()
