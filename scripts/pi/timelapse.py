#!/usr/bin/env python3
"""Time-lapse capture for the Raspberry Pi camera.

Examples (run from the project root):
    # one frame every 30 s for 1 hour, then build an MP4
    python scripts/pi/timelapse.py --out timelapse_1 --interval 30 --duration 3600 --video

    # only save when something changes (plus at least one frame per 2 minutes)
    python scripts/pi/timelapse.py --out door_cam --mode on_change --max-interval 120

    # no camera? try it with synthetic frames
    python scripts/pi/timelapse.py --out demo --source synthetic --interval 1 --duration 10 --gif

Camera sources: picamera2 (python3-picamera2), rpicam-still / libcamera-still,
or synthetic. "auto" tries them in that order. Press Ctrl+C to stop; outputs
requested with --video / --gif are still built.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.cameras import (  # noqa: E402,F401
    Picamera2Camera,
    RpicamStillCamera,
    SyntheticCamera,
    make_camera,
)
from utils.timelapse import (  # noqa: E402
    TimelapseError,
    TimelapseRecorder,
    build_gif,
    build_video,
)


# --------------------------------------------------------------------- loop
def run(camera, recorder, duration=None, poll=1.0,
        clock=time.monotonic, sleep=time.sleep):
    start = clock()
    try:
        while recorder.active:
            now = clock()
            if duration is not None and now - start >= duration:
                break
            path = recorder.offer(camera.capture(), now=now)
            if path:
                print(f"saved {path.name}  (total {recorder.saved})")
            sleep(poll)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    return recorder.stats()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output folder for frames")
    parser.add_argument("--mode", choices=["interval", "on_change"], default="interval")
    parser.add_argument("--interval", type=float, default=10.0,
                        help="seconds between frames (interval mode)")
    parser.add_argument("--min-interval", type=float, default=2.0,
                        help="on_change: minimum seconds between saved frames")
    parser.add_argument("--max-interval", type=float, default=60.0,
                        help="on_change: save at least one frame this often")
    parser.add_argument("--change", type=float, default=0.02,
                        help="on_change: fraction of the frame that must change")
    parser.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-free-mb", type=float, default=500,
                        help="stop when free disk space drops below this")
    parser.add_argument("--source", choices=["auto", "picamera2", "rpicam", "synthetic"],
                        default="auto")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--fps", type=int, default=24, help="fps of the built video")
    parser.add_argument("--video", action="store_true", help="build out/timelapse.mp4 (ffmpeg)")
    parser.add_argument("--gif", action="store_true", help="build out/timelapse.gif (Pillow)")
    args = parser.parse_args(argv)

    recorder = TimelapseRecorder(
        args.out, mode=args.mode, interval_s=args.interval,
        min_interval_s=args.min_interval, max_interval_s=args.max_interval,
        change_fraction=args.change, max_width=args.width,
        jpeg_quality=args.quality, min_free_mb=args.min_free_mb,
        max_frames=args.max_frames,
    )
    camera = make_camera(args.source, args.width, args.height)
    print(f"Camera: {camera.name} | mode: {args.mode} | output: {args.out}")
    poll = min(1.0, args.interval) if args.mode == "interval" else 1.0
    try:
        stats = run(camera, recorder, duration=args.duration, poll=poll)
    finally:
        camera.close()
    print("Done:", stats)

    out = Path(args.out)
    if stats["frames_saved"]:
        if args.video:
            try:
                print("Video:", build_video(out, out / "timelapse.mp4", fps=args.fps))
            except TimelapseError as error:
                print("Video skipped:", error)
        if args.gif:
            print("GIF:", build_gif(out, out / "timelapse.gif"))


if __name__ == "__main__":
    main()
