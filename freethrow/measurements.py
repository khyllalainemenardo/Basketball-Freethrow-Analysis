"""Free-throw angles from 2D joints (FR-12, NFR-R04).

These are angles as projected on the image, not true 3D joint angles.
Every function returns None (NA) when it cannot be computed.
"""

import math

from freethrow.pose import Keypoint

METRICS = ("knee_flexion", "hip_flexion", "elbow_angle", "shoulder_angle", "forearm_from_vertical")


def _angle_between(u: tuple[float, float], v: tuple[float, float]) -> float | None:
    lengths = math.hypot(*u) * math.hypot(*v)
    if not math.isfinite(lengths) or lengths == 0:
        return None
    cosine = (u[0] * v[0] + u[1] * v[1]) / lengths
    if not math.isfinite(cosine):
        return None
    # Rounding can push this slightly past 1, which would crash acos.
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def internal_angle(a: Keypoint, joint: Keypoint, b: Keypoint) -> float | None:
    """Angle at `joint` between the lines to `a` and `b`, from 0 to 180 degrees."""
    if not all(point.usable() for point in (a, joint, b)):
        return None
    return _angle_between((a.x - joint.x, a.y - joint.y), (b.x - joint.x, b.y - joint.y))


def measure(joints: dict[str, Keypoint], size: tuple[int, int] | None = None) -> dict[str, float | None]:
    """Compute every metric from the shooting-side joints of one frame."""

    joints = {name: p for name, p in joints.items() if p.usable(size=size)}

    def angle(a: str, joint: str, b: str) -> float | None:
        if not {a, joint, b} <= joints.keys():
            return None
        return internal_angle(joints[a], joints[joint], joints[b])

    def flexion(a: str, joint: str, b: str) -> float | None:
        internal = angle(a, joint, b)
        return None if internal is None else 180.0 - internal

    forearm = None
    if {"elbow", "wrist"} <= joints.keys():
        elbow, wrist = joints["elbow"], joints["wrist"]
        up = (0.0, -1.0)  # image y grows downward
        forearm = _angle_between((wrist.x - elbow.x, wrist.y - elbow.y), up)

    return {
        "knee_flexion": flexion("hip", "knee", "ankle"),  # 0 = straight leg
        "hip_flexion": flexion("shoulder", "hip", "knee"),  # 0 = upright
        "elbow_angle": angle("shoulder", "elbow", "wrist"),  # 180 = straight arm
        "shoulder_angle": angle("hip", "shoulder", "elbow"),  # 0 = arm hanging down
        "forearm_from_vertical": forearm,  # 0 = pointing straight up
    }
