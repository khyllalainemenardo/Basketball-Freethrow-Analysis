"""Optional MediaPipe hand landmarks for the wrist feasibility check only.

This adapter is not part of the evaluated run schema or the six SRS measures.
It is used by ``freethrow wrist-check`` to investigate whether a hand point
needed for wrist flexion can be detected reliably.
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from freethrow.pose import Keypoint

# Version 1 is pinned in the URL so the checkpoint does not change silently.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path("models/hand_landmarker_v1.task")

WRIST = 0
INDEX_MCP = 5


@dataclass(frozen=True)
class Hand:
    side: str
    score: float
    wrist: Keypoint
    index_mcp: Keypoint


def _ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {MODEL_PATH.name} (first run only)...")
        with TemporaryDirectory(dir=MODEL_PATH.parent) as staging:
            partial = Path(staging) / MODEL_PATH.name
            urllib.request.urlretrieve(MODEL_URL, partial)
            partial.replace(MODEL_PATH)
    return MODEL_PATH


class MediaPipeHands:
    name = "mediapipe-hand-landmarker-v1"

    def __init__(self) -> None:
        checkpoint = _ensure_model().read_bytes()
        self.model_details = {
            "library": "mediapipe",
            "version": mp.__version__,
            "checkpoint": MODEL_PATH.name,
            "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
            "running_mode": "VIDEO",
            "num_hands": 2,
            "hand_point": "index_mcp",
        }
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=checkpoint),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def infer(self, image_bgr: np.ndarray, time_ms: float) -> list[Hand]:
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(time_ms)
        )
        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            if not handedness:
                continue
            category = handedness[0]
            score = float(category.score)
            wrist = landmarks[WRIST]
            index = landmarks[INDEX_MCP]
            hands.append(
                Hand(
                    side=(category.category_name or "unknown").lower(),
                    score=score,
                    wrist=Keypoint(wrist.x * width, wrist.y * height, score),
                    index_mcp=Keypoint(index.x * width, index.y * height, score),
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()
