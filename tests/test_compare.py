"""Uses a made-up run and made-up labels whose errors are known in advance."""

import csv
import json

import cv2
import numpy as np
import pytest

from freethrow.compare import compare, compare_files, load_run
from freethrow.labels import COLUMNS, PHASES, read_labels, write_template
from freethrow.measurements import METRICS, measure
from freethrow.pose import Keypoint

# Standing straight with the arm hanging down: knee flexion 0, elbow angle 180.
POINTS = {
    "shoulder": (100, 100), "elbow": (100, 150), "wrist": (100, 200),
    "hip": (100, 250), "knee": (100, 350), "ankle": (100, 450),
}  # fmt: skip


def label_row(phase, frame, **changes):
    row = {"clip": "clip.mp4", "phase": phase, "source_frame": frame}
    for joint, (x, y) in POINTS.items():
        row |= {f"{joint}_x": x, f"{joint}_y": y}
    return row | changes


def write_labels(path, rows, encoding="utf-8"):
    with open(path, "w", newline="", encoding=encoding) as file:
        writer = csv.DictWriter(file, COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def run_folder(tmp_path):
    """Frame 10 matches the labels, 20 has a 90-degree knee error, 30 has no wrist."""
    folder = tmp_path / "run"
    folder.mkdir()
    settings = {"clip": "clip.mp4", "model": "test", "hand": "right", "min_confidence": 0.5,
                "width": 640, "height": 480}  # fmt: skip
    (folder / "run.json").write_text(json.dumps(settings))
    frames = {10: POINTS, 20: POINTS | {"ankle": (200, 350)}, 30: POINTS}
    with (
        open(folder / "keypoints.csv", "w", newline="") as kp,
        open(folder / "measurements.csv", "w", newline="") as ms,
    ):
        keypoints, measurements = csv.writer(kp), csv.writer(ms)
        keypoints.writerow(["source_frame", "time_ms", "joint", "x_px", "y_px", "confidence"])
        measurements.writerow(["source_frame", "time_ms", *METRICS])
        for frame, points in frames.items():
            usable = {}
            for joint, (x, y) in points.items():
                confidence = 0.1 if frame == 30 and joint == "wrist" else 0.9
                keypoints.writerow([frame, 0, f"right_{joint}", x, y, confidence])
                keypoints.writerow([frame, 0, f"left_{joint}", 0, 0, 0.9])
                if confidence >= 0.5:
                    usable[joint] = Keypoint(x, y, confidence)
            values = measure(usable).values()
            measurements.writerow([frame, 0, *("NA" if v is None else v for v in values)])
    return folder


def test_known_errors_and_missing_estimates(run_folder, tmp_path):
    labels = write_labels(tmp_path / "A.csv", [
        label_row("lowest_knee_bend", 10), label_row("set", 20), label_row("release", 30),
        label_row("follow_through", 31),
    ])  # fmt: skip
    result = compare(load_run(run_folder), read_labels(labels, (640, 480)))

    reference, model = result.angles["knee_flexion"]
    assert reference == pytest.approx({"lowest_knee_bend": 0, "set": 0, "release": 0})
    assert model == pytest.approx({"lowest_knee_bend": 0, "set": 90, "release": 0})
    assert result.angles["elbow_angle"][1]["release"] is None
    assert result.distances["ankle"]["set"] == pytest.approx(2**0.5 * 100)
    assert result.distances["wrist"]["release"] is None
    assert [label.phase for label in result.not_analysed] == ["follow_through"]

    text = compare_files(run_folder, labels)
    knee = next(line for line in text.splitlines() if line.startswith("knee_flexion"))
    elbow = next(line for line in text.splitlines() if line.startswith("elbow_angle"))
    assert knee.split()[1:] == ["3", "30.0", "52.0", "30.0", "100%"]
    assert elbow.split()[1:] == ["2", "0.0", "0.0", "0.0", "67%"]

    with open(run_folder / "comparison_A.csv", newline="") as file:
        rows = {(r["phase"], r["measure"]): r for r in csv.DictReader(file)}
    assert rows["set", "knee_flexion"]["error"] == "90.00"
    assert rows["release", "elbow_angle"]["status"] == "no estimate"
    assert rows["follow_through", "all"]["status"] == "frame not analysed"


def test_unseen_joint_is_excluded_not_counted_as_an_error(run_folder, tmp_path):
    row = label_row("set", 10, wrist_x="NA", wrist_y="")
    labels = write_labels(tmp_path / "A.csv", [row], encoding="utf-8-sig")  # as Excel saves it
    text = compare_files(run_folder, labels)
    assert "no usable label" in next(x for x in text.splitlines() if x.startswith("elbow_angle"))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([label_row("set", 10, knee_x="")], "both x and y"),
        ([label_row("set", 10, knee_x=9999)], "outside"),
        ([label_row("set", 10, knee_x="1o0")], "not a number"),
        ([label_row("set", 1.5)], "whole number"),
        ([label_row("set", "")], "source_frame is not"),
        ([label_row("jump", 10)], "unknown phase"),
        ([label_row("set", 10), label_row("set", 20)], "twice"),
        ([{"clip": "clip.mp4", "phase": "set"}], "nothing has been labelled"),
        ([label_row("set", 10, clip="other.mp4")], "other.mp4"),
    ],
)
def test_label_mistakes_are_refused(run_folder, tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        compare_files(run_folder, write_labels(tmp_path / "A.csv", rows))


def test_template_exports_frames_and_never_overwrites_labels(tmp_path):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    folder = tmp_path / "labels"
    labels = write_template(video, "A", folder)
    assert [f.name for f in sorted((folder / "frames").iterdir())] == [
        "frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg",
    ]  # fmt: skip
    with open(labels, newline="") as file:
        assert [row["phase"] for row in csv.DictReader(file)] == list(PHASES)
    with pytest.raises(ValueError, match="already exists"):
        write_template(video, "A", folder)
