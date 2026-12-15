"""MoveNet SinglePose Lightning, using the official float16 TFLite checkpoint."""

import hashlib
import tarfile
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from freethrow.pose import Keypoint

MODEL_URL = (
    "https://www.kaggle.com/api/v1/models/google/movenet/tfLite/"
    "singlepose-lightning-tflite-float16/1/download"
)
# The same version-4 checkpoint as a bare file; the checksum below must match either way.
FALLBACK_URL = (
    "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4"
    "?lite-format=tflite"
)
MODEL_PATH = Path("models/movenet_lightning_v4_float16.tflite")
MODEL_SHA256 = "0fac2226112d0371903ca86e3853cec24ef603a0b2f96f589b180f0ebdd135ab"
# COCO order after the five face points, separately from the annotation schema.
LANDMARKS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def _from_kaggle(archive: Path) -> bytes:
    urllib.request.urlretrieve(MODEL_URL, archive)
    with tarfile.open(archive, "r:gz") as bundle:
        member = bundle.getmember("4.tflite")
        if not member.isfile() or member.size > 8 * 1024**2:
            raise ValueError("Invalid MoveNet checkpoint archive")
        return bundle.extractfile(member).read()


def _weights() -> bytes:
    if MODEL_PATH.is_file():
        data = MODEL_PATH.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Cached MoveNet checkpoint checksum mismatch")
        return data
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as staging:
        try:
            data = _from_kaggle(Path(staging) / "model.tgz")
        except OSError:
            # Kaggle refuses some cloud build servers; TF Hub serves the same file.
            raw = Path(staging) / "model.tflite"
            urllib.request.urlretrieve(FALLBACK_URL, raw)
            data = raw.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Downloaded MoveNet checkpoint checksum mismatch")
        ready = Path(staging) / "checkpoint"
        ready.write_bytes(data)
        ready.replace(MODEL_PATH)
        return data


class MoveNetLightning:
    name = "movenet-singlepose-lightning-float16-v4"

    def __init__(self):
        from importlib.metadata import version

        from ai_edge_litert.interpreter import Interpreter

        self.model = Interpreter(model_content=_weights(), num_threads=2)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]
        self.output = self.model.get_output_details()[0]
        self.model_details = {
            "library": "ai-edge-litert",
            "version": version("ai-edge-litert"),
            "checkpoint": MODEL_PATH.name,
            "checkpoint_sha256": MODEL_SHA256,
            "input": "full frame, RGB, centered letterbox",
            "confidence": "MoveNet keypoint score",
        }

    def infer(self, image_bgr: np.ndarray, time_ms: float) -> dict[str, Keypoint]:
        height, width = image_bgr.shape[:2]
        _, target_h, target_w, _ = self.input["shape"]
        scale = min(target_w / width, target_h / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (target_w - w) // 2, (target_h - h) // 2
        rgb = cv2.cvtColor(cv2.resize(image_bgr, (w, h)), cv2.COLOR_BGR2RGB)
        tensor = np.zeros((1, target_h, target_w, 3), dtype=self.input["dtype"])
        tensor[0, top : top + h, left : left + w] = rgb
        self.model.set_tensor(self.input["index"], tensor)
        self.model.invoke()
        raw = self.model.get_tensor(self.output["index"])[0, 0]
        points = {}
        for j, joint in enumerate(LANDMARKS):
            for side_index, side in enumerate(("left", "right")):
                y, x, score = map(float, raw[5 + 2 * j + side_index])
                points[f"{side}_{joint}"] = Keypoint(
                    (x * target_w - left) * width / w,
                    (y * target_h - top) * height / h,
                    score,
                )
        return points

    def close(self):
        self.model = None
