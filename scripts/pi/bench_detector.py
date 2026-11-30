#!/usr/bin/env python3
"""Measure the event detector's per-frame latency (no model, no camera needed).

Run on the Raspberry Pi to check the real number, because a PC is about 20x faster:

    python scripts/pi/bench_detector.py                 # 300 synthetic 640x480 frames
    python scripts/pi/bench_detector.py --camera        # use live frames from the Pi camera
    python scripts/pi/bench_detector.py --budget-ms 37  # pass/fail against a latency budget

It times exactly what the runner times: VideoSession.analyze_frame(), which includes the
frame-difference gate AND the occupancy tracker (ENTERED / STATIONARY / SEATED / MOVING
AGAIN / LEFT). It also times the two main pieces separately so you can see where the time
goes. The synthetic scene walks a "person" in, seats them, and walks them out, so every
state of the tracker is exercised (not just an empty room).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.presence import PresenceTracker  # noqa: E402
from utils.video_pipeline import VideoSession  # noqa: E402


def room(person=None, size=(640, 480)):
    w, h = size
    image = Image.new("RGB", size, (120, 120, 122))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, int(h * 0.79), w, h], fill=(95, 90, 85))
    draw.rectangle([int(w * 0.70), int(h * 0.08), int(w * 0.94), int(h * 0.33)], fill=(150, 150, 140))
    if person:
        x0, y0, x1, y1 = person
        draw.rectangle([int(x0 * w / 640), int(y0 * h / 480), int(x1 * w / 640),
                        int(y1 * h / 480)], fill=(35, 40, 55))
    return image


def synthetic_frames(count, size=(640, 480)):
    """empty -> walk in -> sit -> walk out -> empty, repeated to fill ``count`` frames."""
    walk_in = [(x, 100, x + 170, 470) for x in range(0, 300, 60)]
    walk_out = [(x, 100, x + 170, 470) for x in range(300, 640, 80)]
    script = [None] * 8 + walk_in + [(300, 260, 520, 470)] * 24 + walk_out + [None] * 8
    return [room(script[i % len(script)], size) for i in range(count)]


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def summarize(samples):
    return {
        "mean_ms": round(statistics.fmean(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(percentile(samples, 0.95), 3),
        "max_ms": round(max(samples), 3),
    }


def measure(frames, warmup=10, step=0.5):
    session = VideoSession(settings={})
    total, gray_cost, presence_cost = [], [], []
    for i, frame in enumerate(frames):
        t = i * step
        started = time.perf_counter()
        session.analyze_frame(frame, now=t, timestamp_seconds=t)
        elapsed = (time.perf_counter() - started) * 1000
        if i >= warmup:
            total.append(elapsed)
    tracker = PresenceTracker()
    for i, frame in enumerate(frames):
        started = time.perf_counter()
        gray = VideoSession._small_grayscale(frame)
        middle = time.perf_counter()
        tracker.update(gray, i * step)
        done = time.perf_counter()
        if i >= warmup:
            gray_cost.append((middle - started) * 1000)
            presence_cost.append((done - middle) * 1000)
    return {
        "frames": len(total),
        "analyze_frame": summarize(total),
        "convert_resize_blur": summarize(gray_cost),
        "occupancy_tracker": summarize(presence_cost),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--camera", action="store_true", help="use live frames (Pi camera)")
    parser.add_argument("--source", default="auto", help="camera source with --camera")
    parser.add_argument("--budget-ms", type=float, default=37.0,
                        help="latency budget for the mean analyze_frame time (default 37)")
    parser.add_argument("--json", help="also write the result to this file")
    args = parser.parse_args(argv)

    if args.camera:
        from utils.cameras import make_camera

        camera = make_camera(args.source, 640, 480, continuous=True)
        print(f"Capturing {args.frames} frames from {camera.name} ...")
        frames = []
        try:
            for _ in range(args.frames):
                frames.append(camera.capture())
        finally:
            camera.close()
        source = f"live ({camera.name})"
    else:
        frames = synthetic_frames(args.frames)
        source = "synthetic 640x480 scene (enter / sit / leave)"

    result = measure(frames)
    result["source"] = source
    result["budget_ms"] = args.budget_ms
    mean = result["analyze_frame"]["mean_ms"]
    result["within_budget"] = mean <= args.budget_ms
    print(f"\nDetector latency over {result['frames']} frames ({source})")
    print(f"{'':26s} {'mean':>8s} {'median':>8s} {'p95':>8s} {'max':>8s}   (milliseconds)")
    for key, label in (("analyze_frame", "whole detector"),
                       ("convert_resize_blur", "  convert/resize/blur"),
                       ("occupancy_tracker", "  occupancy tracker")):
        s = result[key]
        print(f"{label:26s} {s['mean_ms']:8.2f} {s['median_ms']:8.2f} {s['p95_ms']:8.2f} {s['max_ms']:8.2f}")
    verdict = "PASS" if result["within_budget"] else "FAIL"
    print(f"\n{verdict}: mean {mean:.2f} ms vs budget {args.budget_ms:g} ms")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))
        print(f"Saved {args.json}")
    return result


if __name__ == "__main__":
    main()
