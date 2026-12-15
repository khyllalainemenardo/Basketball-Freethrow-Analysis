"""Run a pose model on one clip and save what it measured."""

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from freethrow.adapters import PoseAdapter
from freethrow.adapters.mediapipe_pose import MediaPipePose
from freethrow.adapters.movenet import MoveNetLightning
from freethrow.measurements import METRICS, measure
from freethrow.pose import FramePose, Keypoint
from freethrow.provenance import file_checksum, write_json
from freethrow.video import frame_step, inspect, read_frames

ADAPTERS: dict[str, type[PoseAdapter]] = {"mediapipe": MediaPipePose, "movenet": MoveNetLightning}

BONES = (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
    ("hip", "knee"), ("knee", "ankle"), ("wrist", "index"),
)  # fmt: skip


def draw(image: np.ndarray, joints: dict[str, Keypoint], values: dict[str, float | None]) -> None:
    for a, b in BONES:
        if a in joints and b in joints:
            start, end = ((round(joints[j].x), round(joints[j].y)) for j in (a, b))
            cv2.line(image, start, end, (0, 200, 255), 2, cv2.LINE_AA)
    for point in joints.values():
        cv2.circle(image, (round(point.x), round(point.y)), 4, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (330, 24 + 22 * len(values)), (0, 0, 0), -1)
    for row, (metric, value) in enumerate(values.items()):
        text = f"{metric}: {'NA' if value is None else f'{value:.0f} deg'}"
        cv2.putText(image, text, (10, 24 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip


@dataclass(frozen=True)
class Summary:
    settings: dict
    frames: int
    ms_per_frame: float
    measured: dict[str, int]  # metric -> frames that were not NA


def analyze_clip(
    video: Path,
    out: Path,
    *,
    hand: str,
    model: str = "mediapipe",
    fps: float | None = None,
    min_confidence: float = 0.5,
    clip_name: str | None = None,
    view: str = "unspecified",
    run_id: str | None = None,
    overlay: bool = True,
    first_frame: int = 0,
    last_frame: int | None = None,
    trial_record: dict | None = None,
    on_frame: Callable[[int], None] = lambda frames: None,
) -> Summary:
    """Write keypoints.csv, measurements.csv, run.json and optionally overlay.mp4."""
    total_started = time.perf_counter()
    source_stat = video.stat()
    info = inspect(video)
    step = frame_step(info.fps, fps)
    out.mkdir(parents=True, exist_ok=True)
    if hand not in ("left", "right") or not 0 <= min_confidence <= 1:
        raise ValueError("Choose a shooting hand and a finite confidence threshold from 0 to 1")
    # An exclusive reservation protects direct callers and concurrent or interrupted runs.
    artifacts = ("run.json", "keypoints.csv", "measurements.csv", "overlay.mp4")
    if any((out / name).exists() for name in artifacts):
        raise ValueError("Results already exist here. Choose a new analysis directory.")
    with (out / ".analysis-id").open("x") as reservation:
        run_id = run_id or uuid4().hex
        reservation.write(run_id)
    source_sha256 = file_checksum(video)

    adapter = ADAPTERS[model]()
    writer = None
    frames = 0
    inference_seconds = 0.0
    measured = dict.fromkeys(METRICS, 0)
    try:
        if overlay:
            writer = cv2.VideoWriter(
                str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info.fps / step,
                (info.width, info.height),
            )  # fmt: skip
            if not writer.isOpened():
                raise RuntimeError("OpenCV could not create the overlay video")
        with (
            open(out / "keypoints.csv", "x", newline="") as kp_file,
            open(out / "measurements.csv", "x", newline="") as ms_file,
        ):
            keypoint_rows, measurement_rows = csv.writer(kp_file), csv.writer(ms_file)
            keypoint_rows.writerow(["source_frame", "time_ms", "joint", "x_px", "y_px", "confidence", "usable"])
            measurement_rows.writerow(["source_frame", "time_ms", *METRICS])

            for source_frame, time_ms, image in read_frames(video, step):
                if source_frame < first_frame:
                    continue
                if last_frame is not None and source_frame > last_frame:
                    break
                started = time.perf_counter()
                pose = FramePose(source_frame, time_ms, adapter.infer(image, time_ms))
                inference_seconds += time.perf_counter() - started

                joints = pose.shooting_side(hand, min_confidence, (info.width, info.height))
                values = measure(joints)
                frames += 1
                for metric, value in values.items():
                    measured[metric] += value is not None

                stamp = [source_frame, f"{time_ms:.2f}"]
                # Raw output keeps every joint, including low-confidence ones (FR-11).
                for joint, p in pose.keypoints.items():
                    keypoint_rows.writerow(
                        [*stamp, joint, float(p.x), float(p.y), float(p.confidence),
                         int(p.usable(min_confidence, (info.width, info.height)))]
                    )
                measurement_rows.writerow(
                    [*stamp, *("NA" if v is None else f"{v:.2f}" for v in values.values())]
                )
                if writer is not None:
                    draw(image, joints, values)
                    writer.write(image)
                on_frame(frames)
    finally:
        if writer is not None:
            writer.release()
        adapter.close()

    # Written last, so a run that failed halfway has no run.json (NFR-R02).
    after = video.stat()
    if (source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns) != (
        after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise ValueError("Source video changed during analysis. Start a new run.")
    if not frames:
        raise ValueError("No frames were analysed")
    settings = {
        "schema_version": 2,
        "view": view,
        "first_frame": first_frame, "last_frame": last_frame, "trial_record": trial_record,
        "definitions": "projected-v1",
        "inference_seconds": inference_seconds,
        "processing_seconds": time.perf_counter() - total_started,
        "run_id": run_id,
        "source_sha256": source_sha256,
        "adapter": model,
        "model_details": getattr(adapter, "model_details", {}),
        "requested_fps": fps,
        "analysed_fps": info.fps / step,
        "frames_analysed": frames,
        "overlay": overlay,
        "coordinate_system": "original image pixels, origin top left",
        "angle_unit": "degrees",
        "metrics": list(METRICS),
        "clip": clip_name or video.name,
        "model": adapter.name,
        "hand": hand,
        "min_confidence": min_confidence,
        "source_fps": info.fps,
        "frame_step": step,
        "width": info.width,
        "height": info.height,
    }
    write_json(out / ".run-pending.json", settings)
    (out / ".run-pending.json").rename(out / "run.json")
    return Summary(settings, frames, 1000 * inference_seconds / frames, measured)
