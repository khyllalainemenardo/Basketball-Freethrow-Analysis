"""Poses with angles that can be checked by hand. Remember that y grows downward."""

import pytest

from freethrow.measurements import internal_angle, measure
from freethrow.pose import FramePose, Keypoint


def kp(x, y, confidence=1.0):
    return Keypoint(x, y, confidence)


STANDING = {
    "shoulder": kp(0, 100), "elbow": kp(0, 150), "wrist": kp(0, 200),
    "hip": kp(0, 250), "knee": kp(0, 350), "ankle": kp(0, 450),
}  # fmt: skip


def test_standing_straight_with_arm_down():
    assert measure(STANDING) == pytest.approx(
        {
            "knee_flexion": 0,
            "hip_flexion": 0,
            "elbow_angle": 180,
            "shoulder_angle": 0,
            "forearm_from_vertical": 180,
        }
    )


def test_set_position_with_forearm_up():
    # Upper arm points forward, forearm points straight up.
    values = measure(STANDING | {"elbow": kp(50, 100), "wrist": kp(50, 50)})
    assert values["elbow_angle"] == pytest.approx(90)
    assert values["shoulder_angle"] == pytest.approx(90)
    assert values["forearm_from_vertical"] == pytest.approx(0)


def test_bent_knee():
    assert measure(STANDING | {"ankle": kp(100, 350)})["knee_flexion"] == pytest.approx(90)


def test_missing_joint_gives_na_only_where_it_is_needed():
    values = measure({k: v for k, v in STANDING.items() if k != "wrist"})
    assert values["elbow_angle"] is None
    assert values["forearm_from_vertical"] is None
    assert values["knee_flexion"] == pytest.approx(0)


def test_overlapping_points_give_na():
    assert internal_angle(kp(5, 5), kp(5, 5), kp(9, 9)) is None


def test_shooting_side_filters_other_hand_and_low_confidence():
    pose = FramePose(0, 0.0, {
        "right_elbow": kp(1, 1, 0.9), "right_wrist": kp(2, 2, 0.2), "left_wrist": kp(3, 3, 0.9),
    })  # fmt: skip
    assert pose.shooting_side("right", 0.5) == {"elbow": kp(1, 1, 0.9)}


@pytest.mark.parametrize("bad_x", [float("nan"), float("inf"), float("-inf"), -1, 640])
def test_invalid_wrist_only_removes_dependent_angles(bad_x):
    values = measure(STANDING | {"wrist": kp(bad_x, 200)}, size=(640, 480))
    assert values["elbow_angle"] is None and values["forearm_from_vertical"] is None
    assert values["knee_flexion"] == pytest.approx(0)
