"""Reading clips and choosing which frames to analyse (FR-04, NFR-P04)."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int  # what the file says; only an estimate


def _open(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return capture


def inspect(path: Path) -> VideoInfo:
    capture = _open(path)
    try:
        ok, image = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not ok or fps <= 0:
            raise ValueError(f"Video has no readable frames or frame rate: {path}")
        # Use the decoded image because phone videos may be rotated on reading.
        height, width = image.shape[:2]
        return VideoInfo(fps, width, height, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()


def frame_step(source_fps: float, target_fps: float | None) -> int:
    """Keep every Nth source frame. 60 -> 30 gives 2. Upsampling is refused."""
    if target_fps is None:
        return 1
    if target_fps <= 0:
        raise ValueError("Target FPS must be positive")
    ratio = source_fps / target_fps
    step = round(ratio)
    # Phones record 59.94 or 29.97, so allow a small difference.
    if step < 1 or abs(ratio - step) > 0.02 * step:
        raise ValueError(
            f"Cannot turn {source_fps:g} FPS into {target_fps:g} FPS by dropping whole frames"
        )
    return step


def read_frames(path: Path, step: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (source_frame, time_ms, BGR image) while keeping original frame numbers."""
    capture = _open(path)
    try:
        source_frame = 0
        while True:
            ok, image = capture.read()
            if not ok:
                return
            if source_frame % step == 0:
                yield source_frame, capture.get(cv2.CAP_PROP_POS_MSEC), image
            source_frame += 1
    finally:
        capture.release()


def frame_jpeg(path: Path, source_frame: int) -> bytes:
    """Decode one original source frame for browsers that cannot play this codec."""
    capture = _open(path)
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame):
            raise ValueError("Frame could not be located")
        ok, image = capture.read()
        if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != source_frame + 1:
            raise ValueError("Frame could not be decoded at its original index")
        ok, jpeg = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Frame preview is unavailable")
        return jpeg.tobytes()
    finally:
        capture.release()
