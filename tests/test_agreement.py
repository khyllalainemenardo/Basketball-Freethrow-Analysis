import csv
import json
from pathlib import Path

import pytest
from test_compare import label_row, write_labels

from freethrow.agreement import agree_files, find_differences


@pytest.fixture
def files(tmp_path):
    """Same set frame with a moved ankle and an unseen wrist; release frames differ."""
    first = write_labels(tmp_path / "A.csv", [
        label_row("lowest_knee_bend", 5), label_row("set", 10), label_row("release", 20),
    ])  # fmt: skip
    second = write_labels(tmp_path / "B.csv", [
        label_row("set", 10, ankle_x=200, ankle_y=350, wrist_x="NA", wrist_y="NA"),
        label_row("release", 22, knee_x=300),
    ])  # fmt: skip
    return first, second


def by_key(differences):
    return {(d.phase, d.measure): d for d in differences}


def test_known_differences(files):
    found = by_key(find_differences(*files))
    assert found["set", "frame"].size == 0
    assert found["set", "ankle"].size == pytest.approx(2**0.5 * 100)
    assert found["set", "knee_flexion"].size == pytest.approx(90)
    assert found["set", "hip"].size == 0
    assert found["set", "wrist"].size is None
    assert found["set", "wrist"].note == "seen by one"
    assert ("set", "elbow_angle") not in found  # needs the wrist


def test_joints_are_not_compared_on_different_frames(files):
    found = [d for d in find_differences(*files) if d.phase == "release"]
    assert [(d.measure, d.size) for d in found] == [("frame", 2)]


def test_phase_labelled_by_one_person_is_reported(files):
    found = by_key(find_differences(*files))["lowest_knee_bend", "frame"]
    assert (found.first, found.second, found.note) == ("5", "NA", "labelled by one")


def test_limits_decide_what_is_flagged(files):
    notes = by_key(find_differences(*files))
    assert notes["set", "ankle"].note == ""
    notes = by_key(find_differences(*files, max_pixels=10, max_degrees=90.5))
    assert notes["set", "ankle"].note == "over the limit"
    assert notes["set", "knee_flexion"].note == ""


def test_report_and_saved_file(files):
    text = agree_files(*files, max_pixels=10, max_degrees=None)
    assert "To settle (4)" in text
    assert "not flagged for: --max-degrees" in text
    with open(Path(text.split("Saved to: ")[-1]), newline="") as file:
        assert {"phase": "set", "measure": "ankle", "unit": "px", "first": "100 450",
                "second": "200 350", "difference": "141.42",
                "note": "over the limit"} in list(csv.DictReader(file))  # fmt: skip


def test_wrong_files_are_refused(files, tmp_path):
    with pytest.raises(ValueError, match="two different"):
        find_differences(files[0], files[0])
    other = write_labels(tmp_path / "C.csv", [label_row("set", 10, clip="other.mp4")])
    with pytest.raises(ValueError, match="different clips"):
        find_differences(files[0], other)


def test_distinct_agreement_results_and_validation(files):
    previous = Path(agree_files(*files, 10, 10).split("Saved to: ")[-1])
    content = previous.read_bytes()
    updated = Path(agree_files(*files, 99, None).split("Saved to: ")[-1])
    assert previous != updated and previous.read_bytes() == content
    manifest = json.loads((updated.parent / "agreement.json").read_text())
    assert manifest["max_pixels"] == 99 and "Unverified source identity" in manifest["identity_check"]
    first, second = files
    metadata = {"width": 640, "height": 480, "hand": "right", "source_sha256": "a" * 64}
    write_labels(second, [label_row("set", 1, **metadata)])
    write_labels(first, [label_row("set", 1, wrist_y=480)])
    with pytest.raises(ValueError, match="outside"):
        find_differences(first, second)
    write_labels(first, [label_row("set", 1, hand="left")])
    with pytest.raises(ValueError, match="sides"):
        find_differences(first, second)
    write_labels(first, [label_row("set", 1, source_sha256="b"*64)])
    with pytest.raises(ValueError, match="checksums"):
        find_differences(first, second)
