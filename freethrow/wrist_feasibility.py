"""Wrist feasibility investigation only.

The SRS and SDD do not define a wrist-flexion measure or a hand landmark.
This module checks whether MediaPipe can supply a wrist and an index-MCP point
often enough to justify a future change request. It deliberately does not add
a metric to ``measurements.py``, the run CSV files, or the label schema.
"""

import csv
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from freethrow.adapters.mediapipe_hands import Hand, MediaPipeHands
from freethrow.adapters.mediapipe_pose import MediaPipePose
from freethrow.measurements import internal_angle
from freethrow.pose import FramePose, Keypoint
from freethrow.provenance import file_checksum, write_json
from freethrow.video import frame_step, inspect, read_frames

STATUSES = ("supported", "no_pose_wrist", "no_hand", "far_hand", "missing_point")
COLUMNS = (
    "source_frame",
    "time_ms",
    "status",
    "pose_wrist_x_px",
    "pose_wrist_y_px",
    "hand_wrist_x_px",
    "hand_wrist_y_px",
    "index_mcp_x_px",
    "index_mcp_y_px",
    "hand_score",
    "distance_px",
    "candidate_wrist_flexion_deg",
)


def candidate_wrist_flexion(
    elbow: Keypoint, wrist: Keypoint, index_mcp: Keypoint
) -> float | None:
    """Unsigned deviation from a straight wrist; 0 degrees means straight."""
    angle = internal_angle(elbow, wrist, index_mcp)
    return None if angle is None else 180.0 - angle


def nearest_hand(
    hands: list[Hand], wrist: Keypoint, max_distance: float | None
) -> tuple[Hand | None, float | None]:
    """Pick the hand whose wrist is closest to the pose wrist."""
    closest: tuple[float, Hand] | None = None
    for hand in hands:
        if not hand.wrist.usable() or not hand.index_mcp.usable():
            continue
        distance = math.hypot(hand.wrist.x - wrist.x, hand.wrist.y - wrist.y)
        if closest is None or distance < closest[0]:
            closest = distance, hand
    if closest is None:
        return None, None
    distance, hand = closest
    if max_distance is not None and distance > max_distance:
        return None, distance
    return hand, distance


def _text(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def run_wrist_feasibility(
    video: Path,
    out: Path,
    *,
    hand: str,
    fps: float | None = None,
    min_confidence: float = 0.5,
    max_hand_distance_fraction: float = 0.15,
    on_frame: Callable[[int], None] = lambda frames: None,
) -> dict:
    """Write a separate feasibility CSV/JSON; never a normal run artifact."""
    if hand not in ("left", "right"):
        raise ValueError("Choose a shooting hand")
    if not 0 <= min_confidence <= 1:
        raise ValueError("Choose a confidence threshold from 0 to 1")
    if not 0 < max_hand_distance_fraction <= 1:
        raise ValueError("Choose a hand-distance fraction greater than 0 and at most 1")

    info = inspect(video)
    step = frame_step(info.fps, fps)
    out.mkdir(parents=True, exist_ok=True)
    artifacts = ("feasibility.csv", "feasibility.json")
    if any((out / name).exists() for name in artifacts):
        raise ValueError("Wrist feasibility results already exist here. Choose a new folder.")

    source_sha256 = file_checksum(video)
    max_distance = max_hand_distance_fraction * min(info.width, info.height)
    counts: Counter[str] = Counter()
    frames = 0

    pose = MediaPipePose()
    try:
        hands = MediaPipeHands()
        try:
            with open(out / "feasibility.csv", "x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(COLUMNS)
                for source_frame, time_ms, image in read_frames(video, step):
                    body = FramePose(
                        source_frame, time_ms, pose.infer(image, time_ms)
                    ).shooting_side(hand, min_confidence, (info.width, info.height))
                    elbow, wrist = body.get("elbow"), body.get("wrist")
                    detected = hands.infer(image, time_ms)
                    chosen, distance = (
                        nearest_hand(detected, wrist, max_distance)
                        if wrist is not None
                        else (None, None)
                    )

                    angle = None
                    if elbow is None or wrist is None:
                        status = "no_pose_wrist"
                    elif not detected:
                        status = "no_hand"
                    elif chosen is None:
                        status = "far_hand"
                    else:
                        angle = candidate_wrist_flexion(elbow, wrist, chosen.index_mcp)
                        status = "supported" if angle is not None else "missing_point"

                    counts[status] += 1
                    frames += 1
                    writer.writerow(
                        [
                            source_frame,
                            f"{time_ms:.2f}",
                            status,
                            _text(None if wrist is None else wrist.x),
                            _text(None if wrist is None else wrist.y),
                            _text(None if chosen is None else chosen.wrist.x),
                            _text(None if chosen is None else chosen.wrist.y),
                            _text(None if chosen is None else chosen.index_mcp.x),
                            _text(None if chosen is None else chosen.index_mcp.y),
                            _text(None if chosen is None else chosen.score),
                            _text(distance),
                            _text(angle),
                        ]
                    )
                    on_frame(frames)

            if not frames:
                raise ValueError("No frames were analysed")
            result = {
                "experimental": True,
                "note": (
                    "Wrist feasibility investigation only. No wrist metric is added to "
                    "measurements.csv or run.json. This is not an accuracy result."
                ),
                "source": str(video),
                "source_sha256": source_sha256,
                "settings": {
                    "hand": hand,
                    "requested_fps": fps,
                    "analysed_fps": info.fps / step,
                    "min_confidence": min_confidence,
                    "max_hand_distance_fraction": max_hand_distance_fraction,
                    "image_size": [info.width, info.height],
                    "hand_point": "index_mcp",
                },
                "models": {
                    "pose": pose.model_details,
                    "hands": hands.model_details,
                },
                "frames": frames,
                "counts": {name: counts[name] for name in STATUSES},
                "coverage": counts["supported"] / frames,
            }
            write_json(out / "feasibility.json", result)
            return result
        finally:
            hands.close()
    finally:
        pose.close()
