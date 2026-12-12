"""Run a pose model on one clip and save what it measured."""

import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from freethrow.adapters import PoseAdapter
from freethrow.adapters.mediapipe_pose import MediaPipePose
from freethrow.measurements import METRICS, measure
from freethrow.pose import FramePose, Keypoint
from freethrow.video import frame_step, inspect, read_frames

ADAPTERS: dict[str, type[PoseAdapter]] = {"mediapipe": MediaPipePose}

BONES = (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
    ("hip", "knee"), ("knee", "ankle"),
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
    overlay: bool = True,
    on_frame: Callable[[int], None] = lambda frames: None,
) -> Summary:
    """Write keypoints.csv, measurements.csv, run.json and optionally overlay.mp4."""
    info = inspect(video)
    step = frame_step(info.fps, fps)
    out.mkdir(parents=True, exist_ok=True)
    # Remove results of an earlier run, so old numbers cannot be mistaken for new ones.
    for old in (out / "run.json", *out.glob("comparison_*.csv")):
        old.unlink(missing_ok=True)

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
            open(out / "keypoints.csv", "w", newline="") as kp_file,
            open(out / "measurements.csv", "w", newline="") as ms_file,
        ):
            keypoint_rows, measurement_rows = csv.writer(kp_file), csv.writer(ms_file)
            keypoint_rows.writerow(["source_frame", "time_ms", "joint", "x_px", "y_px", "confidence"])
            measurement_rows.writerow(["source_frame", "time_ms", *METRICS])

            for source_frame, time_ms, image in read_frames(video, step):
                started = time.perf_counter()
                pose = FramePose(source_frame, time_ms, adapter.infer(image, time_ms))
                inference_seconds += time.perf_counter() - started

                joints = pose.shooting_side(hand, min_confidence)
                values = measure(joints)
                frames += 1
                for metric, value in values.items():
                    measured[metric] += value is not None

                stamp = [source_frame, f"{time_ms:.2f}"]
                # Raw output keeps every joint, including low-confidence ones (FR-11).
                for joint, p in pose.keypoints.items():
                    keypoint_rows.writerow(
                        [*stamp, joint, f"{p.x:.2f}", f"{p.y:.2f}", f"{p.confidence:.4f}"]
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
    settings = {
        "clip": clip_name or video.name,
        "model": adapter.name,
        "hand": hand,
        "min_confidence": min_confidence,
        "source_fps": info.fps,
        "frame_step": step,
        "width": info.width,
        "height": info.height,
    }
    (out / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return Summary(settings, frames, 1000 * inference_seconds / frames, measured)
