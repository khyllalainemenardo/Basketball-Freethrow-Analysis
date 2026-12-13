"""Wrist feasibility is separate from the evaluated run schema."""

import csv
import json

import cv2
import numpy as np
import pytest

from freethrow import wrist_feasibility
from freethrow.adapters.mediapipe_hands import Hand
from freethrow.pose import Keypoint


def keypoint(x, y, confidence=0.9):
    return Keypoint(x, y, confidence)


def test_candidate_wrist_flexion_is_zero_when_straight():
    elbow, wrist, index = keypoint(0, 0), keypoint(0, 10), keypoint(0, 20)
    assert wrist_feasibility.candidate_wrist_flexion(elbow, wrist, index) == pytest.approx(0)
    bent = wrist_feasibility.candidate_wrist_flexion(elbow, wrist, keypoint(10, 10))
    assert bent == pytest.approx(90)


def test_candidate_needs_usable_points():
    assert (
        wrist_feasibility.candidate_wrist_flexion(
            keypoint(0, 0), keypoint(0, 10), keypoint(float("nan"), 20)
        )
        is None
    )


def test_nearest_hand_uses_the_pose_wrist_and_rejects_far_hands():
    near = Hand("right", 0.9, keypoint(50, 100), keypoint(50, 120))
    far = Hand("left", 0.9, keypoint(500, 500), keypoint(500, 520))
    chosen, distance = wrist_feasibility.nearest_hand(
        [far, near], keypoint(51, 101), max_distance=100
    )
    assert chosen is near and distance == pytest.approx(2**0.5)
    chosen, distance = wrist_feasibility.nearest_hand(
        [far], keypoint(51, 101), max_distance=100
    )
    assert chosen is None and distance is not None


class FakePose:
    model_details = {"name": "fake-pose"}

    def infer(self, image, time_ms):
        return {"right_elbow": keypoint(50, 30), "right_wrist": keypoint(50, 50)}

    def close(self):
        pass


class FakeHands:
    model_details = {"name": "fake-hands"}

    def __init__(self, detected=True):
        self.detected = detected

    def infer(self, image, time_ms):
        return (
            [Hand("right", 0.9, keypoint(50, 50), keypoint(50, 70))]
            if self.detected
            else []
        )

    def close(self):
        pass


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (100, 80))
    for _ in range(3):
        writer.write(np.zeros((80, 100, 3), np.uint8))
    writer.release()
    return path


def test_feasibility_writes_only_its_own_artifacts(video, tmp_path, monkeypatch):
    monkeypatch.setattr(wrist_feasibility, "MediaPipePose", FakePose)
    monkeypatch.setattr(
        wrist_feasibility, "MediaPipeHands", lambda: FakeHands(detected=True)
    )
    out = tmp_path / "wrist"
    result = wrist_feasibility.run_wrist_feasibility(video, out, hand="right")

    assert result["experimental"] is True
    assert result["counts"]["supported"] == 3
    assert result["coverage"] == 1
    assert not (out / "run.json").exists()
    assert not (out / "measurements.csv").exists()
    with (out / "feasibility.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["supported"] * 3
    assert float(rows[0]["candidate_wrist_flexion_deg"]) == pytest.approx(0)
    record = json.loads((out / "feasibility.json").read_text())
    assert record["settings"]["hand_point"] == "index_mcp"
    with pytest.raises(ValueError, match="already exist"):
        wrist_feasibility.run_wrist_feasibility(video, out, hand="right")


def test_missing_hand_is_reported_as_na(video, tmp_path, monkeypatch):
    monkeypatch.setattr(wrist_feasibility, "MediaPipePose", FakePose)
    monkeypatch.setattr(
        wrist_feasibility, "MediaPipeHands", lambda: FakeHands(detected=False)
    )
    out = tmp_path / "wrist"
    result = wrist_feasibility.run_wrist_feasibility(video, out, hand="right")
    assert result["counts"]["no_hand"] == 3
    with (out / "feasibility.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["candidate_wrist_flexion_deg"] == "NA"


def test_hand_landmarks_are_mapped_to_pixels(monkeypatch):
    from freethrow.adapters.mediapipe_hands import MediaPipeHands

    class Category:
        category_name = "Right"
        score = 0.8

    class Landmark:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class Result:
        hand_landmarks = [
            [Landmark(0.1, 0.25), *[Landmark(0, 0) for _ in range(4)], Landmark(0.3, 0.5)]
            + [Landmark(0, 0) for _ in range(15)]
        ]
        handedness = [[Category()]]

    class Landmarker:
        def detect_for_video(self, image, time_ms):
            return Result()

    adapter = MediaPipeHands.__new__(MediaPipeHands)
    adapter._landmarker = Landmarker()
    hands = adapter.infer(np.zeros((80, 100, 3), np.uint8), 0)
    assert len(hands) == 1
    assert hands[0].side == "right" and hands[0].score == 0.8
    assert (hands[0].wrist.x, hands[0].wrist.y) == (10, 20)
    assert (hands[0].index_mcp.x, hands[0].index_mcp.y) == (30, 40)
