"""MediaPipe Pose Landmarker adapter."""

import hashlib
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from freethrow.pose import Keypoint

# The "/1/" pins the checkpoint version, so results stay reproducible (NFR-R02).
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_PATH = Path("models/pose_landmarker_full_v1.task")

# MediaPipe's landmark numbers for our joints.
LANDMARKS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_index": 19, "right_index": 20,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}  # fmt: skip


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {MODEL_PATH.name} (first run only)...")
        with TemporaryDirectory(dir=MODEL_PATH.parent) as staging:
            partial = Path(staging) / MODEL_PATH.name
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_PATH)
    return MODEL_PATH


class MediaPipePose:
    name = "mediapipe-pose-full-v1"

    def __init__(self) -> None:
        checkpoint = _ensure_model().read_bytes()
        self.model_details = {
            "library": "mediapipe", "version": mp.__version__, "checkpoint": MODEL_PATH.name,
            "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
            "running_mode": "VIDEO", "num_poses": 1,
        }
        options = vision.PoseLandmarkerOptions(
            # Passing the bytes avoids path problems on Windows.
            base_options=BaseOptions(model_asset_buffer=checkpoint),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def infer(self, image_bgr: np.ndarray, time_ms: float) -> dict[str, Keypoint]:
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(time_ms)
        )
        if not result.pose_landmarks:
            return {}
        person = result.pose_landmarks[0]
        # MediaPipe returns 0-1 positions; convert them to pixels.
        return {
            joint: Keypoint(person[i].x * width, person[i].y * height, person[i].visibility)
            for joint, i in LANDMARKS.items()
        }

    def close(self) -> None:
        self._landmarker.close()
