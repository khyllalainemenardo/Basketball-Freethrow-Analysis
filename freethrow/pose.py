"""The common joint format that every pose model is converted into (FR-11)."""

from dataclasses import dataclass

# The six joints the annotators label (FR-07), without left/right.
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


@dataclass(frozen=True)
class Keypoint:
    """A joint in original-image pixels. y grows DOWNWARD, as in all images."""

    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class FramePose:
    source_frame: int
    time_ms: float
    # e.g. {"right_elbow": Keypoint(...)}. Undetected joints are simply absent.
    keypoints: dict[str, Keypoint]

    def shooting_side(self, hand: str, min_confidence: float) -> dict[str, Keypoint]:
        """Return the shooting-side joints that are confident enough to use.

        A low-confidence joint is left out, so anything computed from it
        becomes NA instead of a wrong number.
        """
        usable = {}
        for joint in JOINTS:
            point = self.keypoints.get(f"{hand}_{joint}")
            if point is not None and point.confidence >= min_confidence:
                usable[joint] = point
        return usable
