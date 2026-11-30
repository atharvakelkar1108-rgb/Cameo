"""Calibrate CAMEO's event gate from local, timestamp-annotated video frames.

The sweep replays the production VideoSession gate without loading a VLM.
Calibration labels are assumed to be exhaustive event timestamps.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.video_pipeline import (
    LEARNED_THRESHOLD_MAX,
    LEARNED_THRESHOLD_MIN,
    VideoSession,
)


DEFAULT_THRESHOLDS = (
    0.65, 0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25,
)


def parse_thresholds(value):
    try:
        thresholds = [float(item.strip()) for item in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Thresholds must be comma-separated numbers."
        ) from None
    if not thresholds or any(
        not math.isfinite(item)
        or not LEARNED_THRESHOLD_MIN <= item <= LEARNED_THRESHOLD_MAX
        for item in thresholds
    ):
        raise argparse.ArgumentTypeError(
            f"Thresholds must be between {LEARNED_THRESHOLD_MIN} and "
            f"{LEARNED_THRESHOLD_MAX}."
        )
    if len(set(thresholds)) != len(thresholds):
        raise argparse.ArgumentTypeError("Threshold values must be unique.")
    return tuple(thresholds)


def load_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("The manifest root must be a JSON object.")
    videos = payload.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("The manifest must contain a non-empty 'videos' list.")
    tolerance = payload.get("event_timestamp_tolerance_seconds", 0.5)
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            "event_timestamp_tolerance_seconds must be a non-negative number."
        )

    normalized_videos = []
    for video_index, video in enumerate(videos):
        if not isinstance(video, dict):
            raise ValueError(f"Video entry {video_index} must be an object.")
        video_id = video.get("id", f"video-{video_index + 1}")
        if not isinstance(video_id, str) or not video_id.strip():
            raise ValueError("Each video id must be a non-empty string.")
        frames = video.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError(
                f"Video {video_id} needs a non-empty frames list."
            )
        events = video.get("event_timestamps_seconds")
        if not isinstance(events, list) or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in events
        ):
            raise ValueError(
                "Each video needs an exhaustive event_timestamps_seconds list "
                "of non-negative numbers (use [] when no events occur)."
            )

        normalized_frames = []
        previous_timestamp = None
        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise ValueError("Each frame entry must be an object.")
            timestamp = frame.get("timestamp_seconds")
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
                or timestamp < 0
            ):
                raise ValueError(
                    "Each frame needs a non-negative numeric timestamp_seconds."
                )
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise ValueError(
                    f"Frame timestamps must strictly increase in video {video_id}."
                )
            previous_timestamp = timestamp
            image_name = frame.get("image")
            if not isinstance(image_name, str) or not image_name.strip():
                raise ValueError("Each frame needs an image path.")
            image_path = (manifest_path.parent / image_name).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Video {video_id} frame "
                    f"{frame_index} is missing: {image_path}"
                )
            audio_rms = frame.get("audio_rms")
            if audio_rms is not None and (
                isinstance(audio_rms, bool)
                or not isinstance(audio_rms, (int, float))
                or not math.isfinite(audio_rms)
                or not 0 <= audio_rms <= 1
            ):
                raise ValueError("Frame audio_rms must be between 0 and 1.")
            normalized_frames.append({
                "image_path": image_path,
                "timestamp_seconds": float(timestamp),
                "audio_rms": audio_rms,
            })

        normalized_videos.append({
            "id": video_id,
            "id_explicit": "id" in video,
            "frames": normalized_frames,
            "event_timestamps_seconds": sorted(float(value) for value in events),
        })

    return {
        "name": manifest_path.name,
        "tolerance_seconds": float(tolerance),
        "videos": normalized_videos,
    }


def _validate_disjoint_manifests(calibration_manifest, test_manifest):
    calibration_ids = {
        video["id"]
        for video in calibration_manifest["videos"]
        if video["id_explicit"]
    }
    test_ids = {
        video["id"]
        for video in test_manifest["videos"]
        if video["id_explicit"]
    }
    overlapping_ids = calibration_ids & test_ids
    if overlapping_ids:
        raise ValueError(
            "Calibration and held-out manifests share explicit video IDs."
        )

    calibration_paths = {
        frame["image_path"]
        for video in calibration_manifest["videos"]
        for frame in video["frames"]
    }
    test_paths = {
        frame["image_path"]
        for video in test_manifest["videos"]
        for frame in video["frames"]
    }
    if calibration_paths & test_paths:
        raise ValueError(
            "Calibration and held-out manifests reuse frame image paths."
        )

    if (
        calibration_manifest["tolerance_seconds"]
        != test_manifest["tolerance_seconds"]
    ):
        raise ValueError(
            "Calibration and held-out manifests must use the same event "
            "timestamp tolerance."
        )


def match_inferences(inference_timestamps, event_timestamps, tolerance):
    """Match each inference to at most one annotated event."""
    unmatched = set(range(len(event_timestamps)))
    matched = 0
    for inferred in sorted(inference_timestamps):
        candidates = [
            index
            for index in unmatched
            if abs(inferred - event_timestamps[index]) <= tolerance
        ]
        if candidates:
            nearest = min(
                candidates,
                key=lambda index: abs(inferred - event_timestamps[index]),
            )
            unmatched.remove(nearest)
            matched += 1
    return {
        "matched_events": matched,
        "missed_events": len(event_timestamps) - matched,
        "false_positive_inferences": len(inference_timestamps) - matched,
    }


def _video_result(video, threshold, tolerance):
    frames = video["frames"]
    session = VideoSession(
        settings={"initial_event_threshold": threshold},
        started_at=0.0,
    )
    inference_timestamps = []
    gate_elapsed_ms = 0.0
    first_timestamp = frames[0]["timestamp_seconds"]

    for frame in frames:
        with Image.open(frame["image_path"]) as source:
            image = source.convert("RGB")
        timestamp = frame["timestamp_seconds"]
        now = timestamp - first_timestamp
        start = time.perf_counter()
        decision = session.analyze_frame(
            image,
            now=now,
            timestamp_seconds=timestamp,
            audio_rms=frame["audio_rms"],
        )
        gate_elapsed_ms += (time.perf_counter() - start) * 1000
        if decision["should_infer"]:
            inference_timestamps.append(timestamp)
            session.advance_reference_frame(image, now, timestamp)

    events = video["event_timestamps_seconds"]
    match = match_inferences(
        inference_timestamps,
        events,
        tolerance,
    )
    duration = frames[-1]["timestamp_seconds"] - first_timestamp
    event_recall = (
        match["matched_events"] / len(events)
        if events
        else None
    )
    precision = (
        match["matched_events"] / len(inference_timestamps)
        if inference_timestamps
        else None
    )
    f1 = (
        2 * precision * event_recall / (precision + event_recall)
        if precision is not None
        and event_recall is not None
        and precision + event_recall
        else 0.0
        if precision == 0 and event_recall == 0
        else None
    )
    return {
        "video_id": video["id"],
        "frames": len(frames),
        "annotated_events": len(events),
        "vlm_calls_estimated": len(inference_timestamps),
        "duration_seconds": round(duration, 3),
        "vlm_calls_per_minute": (
            round(len(inference_timestamps) * 60 / duration, 3)
            if duration > 0
            else None
        ),
        **match,
        "event_recall": round(event_recall, 4) if event_recall is not None else None,
        "event_precision": round(precision, 4) if precision is not None else None,
        "event_f1": round(f1, 4) if f1 is not None else None,
        "missed_event_rate": (
            round(match["missed_events"] / len(events), 4)
            if events
            else None
        ),
        "gate_cpu_ms_per_frame": round(gate_elapsed_ms / len(frames), 4),
    }


def evaluate_manifest(manifest, threshold):
    video_results = [
        _video_result(video, threshold, manifest["tolerance_seconds"])
        for video in manifest["videos"]
    ]
    frames = sum(video["frames"] for video in video_results)
    events = sum(video["annotated_events"] for video in video_results)
    calls = sum(video["vlm_calls_estimated"] for video in video_results)
    matched = sum(video["matched_events"] for video in video_results)
    missed = sum(video["missed_events"] for video in video_results)
    false_positives = sum(
        video["false_positive_inferences"] for video in video_results
    )
    duration = sum(video["duration_seconds"] for video in video_results)
    gate_cost_weighted = sum(
        video["gate_cpu_ms_per_frame"] * video["frames"]
        for video in video_results
    )
    recall = matched / events if events else None
    precision = matched / calls if calls else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else 0.0
        if precision == 0 and recall == 0
        else None
    )
    return {
        "initial_event_threshold": threshold,
        "videos": video_results,
        "totals": {
            "frames": frames,
            "annotated_events": events,
            "vlm_calls_estimated": calls,
            "matched_events": matched,
            "missed_events": missed,
            "false_positive_inferences": false_positives,
            "duration_seconds": round(duration, 3),
            "vlm_calls_per_minute": (
                round(calls * 60 / duration, 3)
                if duration > 0
                else None
            ),
            "invocation_reduction_pct": (
                round(100 * (frames - calls) / frames, 2)
                if frames
                else None
            ),
            "event_recall": round(recall, 4) if recall is not None else None,
            "event_precision": (
                round(precision, 4) if precision is not None else None
            ),
            "event_f1": round(f1, 4) if f1 is not None else None,
            "missed_event_rate": (
                round(missed / events, 4) if events else None
            ),
            "false_positive_inferences_per_minute": (
                round(false_positives * 60 / duration, 3)
                if duration > 0
                else None
            ),
            "gate_cpu_ms_per_frame": (
                round(gate_cost_weighted / frames, 4)
                if frames
                else None
            ),
        },
    }


def pareto_thresholds(results):
    eligible = [
        item for item in results
        if item["totals"]["event_recall"] is not None
        and item["totals"]["vlm_calls_per_minute"] is not None
    ]
    frontier = []
    for candidate in eligible:
        recall = candidate["totals"]["event_recall"]
        calls = candidate["totals"]["vlm_calls_per_minute"]
        dominated = any(
            other is not candidate
            and other["totals"]["event_recall"] >= recall
            and other["totals"]["vlm_calls_per_minute"] <= calls
            and (
                other["totals"]["event_recall"] > recall
                or other["totals"]["vlm_calls_per_minute"] < calls
            )
            for other in eligible
        )
        if not dominated:
            frontier.append(candidate["initial_event_threshold"])
    return sorted(frontier)


def choose_threshold(results, min_event_recall, max_calls_per_minute=None):
    feasible = []
    for item in results:
        totals = item["totals"]
        recall = totals["event_recall"]
        calls = totals["vlm_calls_per_minute"]
        if recall is None or recall < min_event_recall:
            continue
        if max_calls_per_minute is not None and (
            calls is None or calls > max_calls_per_minute
        ):
            continue
        feasible.append(item)
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda item: (
            item["totals"]["vlm_calls_per_minute"]
            if item["totals"]["vlm_calls_per_minute"] is not None
            else item["totals"]["vlm_calls_estimated"],
            -item["totals"]["event_recall"],
            item["initial_event_threshold"],
        ),
    )["initial_event_threshold"]


def calibrate(
    calibration_manifest,
    thresholds=DEFAULT_THRESHOLDS,
    min_event_recall=0.9,
    max_calls_per_minute=None,
    test_manifest=None,
):
    if test_manifest is not None:
        _validate_disjoint_manifests(calibration_manifest, test_manifest)
    if not math.isfinite(min_event_recall) or not 0 <= min_event_recall <= 1:
        raise ValueError("Minimum event recall must be between 0 and 1.")
    if max_calls_per_minute is not None and (
        not math.isfinite(max_calls_per_minute)
        or max_calls_per_minute <= 0
    ):
        raise ValueError("Maximum VLM calls per minute must be positive.")
    calibration_results = [
        evaluate_manifest(calibration_manifest, threshold)
        for threshold in thresholds
    ]
    selected = choose_threshold(
        calibration_results,
        min_event_recall,
        max_calls_per_minute,
    )
    holdout = None
    if test_manifest is not None and selected is not None:
        recommended_result = evaluate_manifest(test_manifest, selected)
        default_result = (
            recommended_result
            if selected == 1.0
            else evaluate_manifest(test_manifest, 1.0)
        )
        holdout = {
            "recommended_threshold": selected,
            "recommended": recommended_result,
            "default_threshold": 1.0,
            "default": default_result,
        }
    return {
        "report_title": "CAMEO Event-Gate Calibration",
        "generated_at_utc": (
            datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        ),
        "method": (
            "Replays the production VideoSession event gate. No VLM is loaded; "
            "the initial threshold is held fixed and caption-feedback learning "
            "is therefore inactive during this offline sweep."
        ),
        "annotation_assumption": (
            "Event timestamps are exhaustive. Each inferred frame can match "
            "at most one event within the configured tolerance."
        ),
        "metrics_scope": (
            "VLM calls are estimated gate decisions, not executed model calls. "
            "Gate CPU time covers image-gate processing on this host and excludes "
            "image file decoding, browser work, and VLM inference. Calls per "
            "minute use the first-to-last supplied frame timestamps, not an "
            "unprovided full video duration."
        ),
        "calibration_manifest": calibration_manifest["name"],
        "test_manifest": test_manifest["name"] if test_manifest else None,
        "event_timestamp_tolerance_seconds": (
            calibration_manifest["tolerance_seconds"]
        ),
        "selection_constraints": {
            "minimum_event_recall": min_event_recall,
            "maximum_vlm_calls_per_minute": max_calls_per_minute,
        },
        "threshold_sweep": calibration_results,
        "pareto_frontier_thresholds": pareto_thresholds(calibration_results),
        "recommended_threshold": selected,
        "recommendation_status": (
            "selected"
            if selected is not None
            else "no_threshold_meets_constraints"
        ),
        "held_out_test": holdout,
        "limitations": [
            "The recommendation is specific to the supplied calibration clips, annotations, sampling cadence, camera, and audio availability.",
            "A separate held-out test manifest is needed to estimate generalization; do not report calibration metrics as test performance.",
            "Event timestamp matching measures temporal coverage, not semantic correctness of generated captions.",
            "Production caption-feedback adaptation can change the threshold after inference; this tool calibrates only the initial fixed threshold.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_manifest", type=Path)
    parser.add_argument(
        "--test-manifest",
        type=Path,
        help="Separate held-out manifest; never used to select the threshold.",
    )
    parser.add_argument(
        "--thresholds",
        type=parse_thresholds,
        default=DEFAULT_THRESHOLDS,
        help=(
            f"Comma-separated thresholds from {LEARNED_THRESHOLD_MIN} "
            f"to {LEARNED_THRESHOLD_MAX} (default: "
            + ",".join(str(item) for item in DEFAULT_THRESHOLDS)
            + ")"
        ),
    )
    parser.add_argument("--min-event-recall", type=float, default=0.9)
    parser.add_argument("--max-vlm-calls-per-minute", type=float)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/event_gate_calibration.json"),
    )
    args = parser.parse_args()
    if not 0 <= args.min_event_recall <= 1:
        parser.error("--min-event-recall must be between 0 and 1")
    if args.max_vlm_calls_per_minute is not None and (
        not math.isfinite(args.max_vlm_calls_per_minute)
        or args.max_vlm_calls_per_minute <= 0
    ):
        parser.error("--max-vlm-calls-per-minute must be positive")

    calibration_manifest = load_manifest(args.calibration_manifest)
    test_manifest = (
        load_manifest(args.test_manifest)
        if args.test_manifest is not None
        else None
    )
    report = calibrate(
        calibration_manifest,
        args.thresholds,
        args.min_event_recall,
        args.max_vlm_calls_per_minute,
        test_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Recommendation: {report['recommended_threshold']} "
        f"({report['recommendation_status']})"
    )
    print(f"Pareto thresholds: {report['pareto_frontier_thresholds']}")
    print(f"Saved calibration report to {args.output.resolve()}")


if __name__ == "__main__":
    main()
