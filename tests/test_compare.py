"""Uses a made-up run and made-up labels whose errors are known in advance."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from freethrow.compare import compare, compare_files, coverage_counts, load_run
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
        extra = sorted(set().union(*(row.keys() for row in rows)) - set(COLUMNS))
        writer = csv.DictWriter(file, [*COLUMNS, *extra], restval="")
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
    assert reference == pytest.approx({"lowest_knee_bend": 0, "set": 0, "release": 0, "follow_through": 0})
    assert model == pytest.approx({"lowest_knee_bend": 0, "set": 90, "release": 0})
    assert result.angles["elbow_angle"][1]["release"] is None
    assert result.distances["ankle"]["set"] == pytest.approx(2**0.5 * 100)
    assert result.distances["wrist"]["release"] is None
    assert [label.phase for label in result.not_analysed] == ["follow_through"]

    text = compare_files(run_folder, labels)
    knee = next(line for line in text.splitlines() if line.startswith("knee_flexion"))
    elbow = next(line for line in text.splitlines() if line.startswith("elbow_angle"))
    assert knee.split()[1:] == ["3", "30.0", "52.0", "30.0"]
    assert elbow.split()[1:] == ["2", "0.0", "0.0", "0.0"]

    counts = coverage_counts(result)["elbow_angle"]
    assert counts == {"eligible": 4, "sampled": 3, "measured": 2, "skipped": 1,
                      "unavailable": 1, "overall_percent": 50, "sampled_percent": pytest.approx(200/3)}
    with open(Path(text.split("Saved to: ")[-1]), newline="") as file:
        rows = {(r["phase"], r["measure"]): r for r in csv.DictReader(file)}
    assert rows["set", "knee_flexion"]["error"] == "90.00"
    assert rows["release", "elbow_angle"]["status"] == "no estimate"
    assert rows["follow_through", "knee_flexion"]["status"] == "frame not analysed"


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
    assert [f.name for f in sorted((folder / "frames").glob("*.jpg"))] == [
        "frame_00000.jpg", "frame_00001.jpg", "frame_00002.jpg",
    ]  # fmt: skip
    with open(labels, newline="") as file:
        assert [row["phase"] for row in csv.DictReader(file)] == list(PHASES)
    with pytest.raises(ValueError, match="already exists"):
        write_template(video, "A", folder)


def test_overall_and_sampled_coverage_retain_skipped_release(run_folder, tmp_path):
    path = write_labels(tmp_path / "A.csv", [label_row("set", 10), label_row("release", 11)])
    output = compare_files(run_folder, path)
    artifact = Path(output.split("Saved to: ")[-1]).parent
    record = json.loads((artifact / "comparison.json").read_text())
    expected = {"eligible": 2, "sampled": 1, "measured": 1, "skipped": 1,
                "unavailable": 0, "overall_percent": 50, "sampled_percent": 100}
    assert record["coverage"]["elbow_angle"] == expected
    assert record["coverage"]["wrist_distance"] == expected
    assert "Unverified source identity" in output


def test_empty_denominators_are_explicit(run_folder, tmp_path):
    path = write_labels(tmp_path / "A.csv", [label_row("release", 11, wrist_x="NA", wrist_y="NA")])
    counts = coverage_counts(compare(load_run(run_folder), read_labels(path)))
    assert counts["elbow_angle"]["overall_percent"] is None
    assert counts["knee_flexion"]["overall_percent"] == 0
    assert counts["knee_flexion"]["sampled_percent"] is None


@pytest.mark.parametrize("bad", ["NaN", "inf", "-inf", "-1", "640"])
def test_invalid_label_rejected_with_declared_image_bounds(tmp_path, bad):
    path = write_labels(tmp_path / "A.csv", [label_row("set", 1, wrist_x=bad, width=640, height=480)])
    with pytest.raises(ValueError, match="finite|outside"):
        read_labels(path)


def test_comparison_versions_and_identity(run_folder, tmp_path):
    from freethrow.provenance import file_checksum

    manifest = run_folder / "run.json"
    settings = json.loads(manifest.read_text()) | {"source_sha256": "a" * 64}
    manifest.write_text(json.dumps(settings))
    metadata = {"source_sha256": "a" * 64, "hand": "right"}
    labels = tmp_path / "final.csv"
    write_labels(labels, [label_row("set", 10, **metadata)])
    first = Path(compare_files(run_folder, labels, "pilot-v1").split("Saved to: ")[-1]).parent
    original = (first / "pairs.csv").read_bytes()
    checksum = file_checksum(labels)
    write_labels(labels, [label_row("set", 20, **metadata)])
    second = Path(compare_files(run_folder, labels, "pilot-v2").split("Saved to: ")[-1]).parent
    record = json.loads((first / "comparison.json").read_text())
    assert first != second and (first / "pairs.csv").read_bytes() == original
    assert record["reference"]["sha256"] == checksum != file_checksum(labels)
    assert record["reviewed_version"] == "pilot-v1"
    assert "match" in record["identity_check"]
    for change, message in [({"hand": "left"}, "sides"), ({"source_sha256": "b"*64}, "checksums")]:
        write_labels(labels, [label_row("set", 10, **(metadata | change))])
        with pytest.raises(ValueError, match=message):
            compare_files(run_folder, labels)
    assert len(list((run_folder / "comparisons").iterdir())) == 2


def test_bad_archived_measurements_do_not_surface_as_estimates(run_folder):
    path = run_folder / "measurements.csv"
    with path.open(newline="") as source:
        reader = csv.DictReader(source)
        fields, rows = reader.fieldnames, list(reader)
    rows[0].update(elbow_angle="nan", shoulder_angle="inf", knee_flexion="-inf", hip_flexion="-3")
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(rows)
    kp = run_folder / "keypoints.csv"
    kp.write_text(kp.read_text().replace("right_wrist,100,200", "right_wrist,640,200"))
    run = load_run(run_folder)
    assert all(value is None for value in run.measurements[10].values())
    assert "wrist" not in run.joints[10]


def test_legacy_rounded_confidence_is_conservative(run_folder):
    kp = run_folder / "keypoints.csv"
    kp.write_text(kp.read_text().replace("right_wrist,100,200,0.9", "right_wrist,100,200,0.5000"))
    run = load_run(run_folder)
    assert "wrist" not in run.joints[10]
    assert run.measurements[10]["elbow_angle"] is None
    assert run.measurements[10]["knee_flexion"] == 0


def test_legacy_plain_frame_supplies_bounds_without_claiming_identity(tmp_path):
    from freethrow.labels import read_label_file

    frames = tmp_path / "frames"
    frames.mkdir()
    assert cv2.imwrite(str(frames / "frame_00010.jpg"), np.zeros((480, 640, 3), np.uint8))
    path = write_labels(tmp_path / "A.csv", [label_row("set", 10)])
    record = read_label_file(path)
    assert record.size == (640, 480) and record.source_sha256 is None
    write_labels(path, [label_row("set", 10, ankle_y=480)])
    with pytest.raises(ValueError, match="outside"):
        read_label_file(path)
