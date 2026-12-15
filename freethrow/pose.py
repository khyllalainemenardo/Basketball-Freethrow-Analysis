"""The common joint format that every pose model is converted into (FR-11)."""

import math
from dataclasses import dataclass

# The six joints the annotators label (FR-07), without left/right.
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


ANNOTATION_JOINTS = (*JOINTS, "index")


@dataclass(frozen=True)
class Keypoint:
    """A joint in original-image pixels. y grows DOWNWARD, as in all images."""

    x: float
    y: float
    confidence: float

    def usable(self, threshold: float = 0.0, size: tuple[int, int] | None = None) -> bool:
        return (
            math.isfinite(self.x) and math.isfinite(self.y)
            and self.x >= 0 and self.y >= 0
            and (size is None or (self.x < size[0] and self.y < size[1]))
            and 0 <= threshold <= self.confidence <= 1
        )


@dataclass(frozen=True)
class FramePose:
    source_frame: int
    time_ms: float
    # e.g. {"right_elbow": Keypoint(...)}. Undetected joints are simply absent.
    keypoints: dict[str, Keypoint]

    def shooting_side(
        self, hand: str, min_confidence: float, size: tuple[int, int] | None = None
    ) -> dict[str, Keypoint]:
        """Return the shooting-side joints that are confident enough to use.

        A low-confidence joint is left out, so anything computed from it
        becomes NA instead of a wrong number.
        """
        usable = {}
        for joint in ANNOTATION_JOINTS:
            point = self.keypoints.get(f"{hand}_{joint}")
            if point is not None and point.usable(min_confidence, size):
                usable[joint] = point
        return usable
