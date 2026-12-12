"""Hand-labelled reference points: the blank template and reading it back (FR-07)."""

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2

from freethrow.pose import JOINTS, Keypoint
from freethrow.video import read_frames

PHASES = ("lowest_knee_bend", "set", "release", "follow_through")
COLUMNS = ["clip", "phase", "source_frame", *(f"{j}_{axis}" for j in JOINTS for axis in "xy")]


@dataclass(frozen=True)
class LabelledFrame:
    clip: str
    phase: str
    source_frame: int
    # Shooting-side joints. A joint the annotator could not see is absent.
    joints: dict[str, Keypoint]


def write_template(video: Path, annotator: str, folder: Path) -> Path:
    """Export plain frames, with no model output on them, and an empty label file."""
    labels = folder / f"{annotator}.csv"
    if labels.exists():
        raise ValueError(f"{labels} already exists; it was not changed")
    frames = folder / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for source_frame, _, image in read_frames(video):
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"Could not save frame {source_frame}")
        (frames / f"frame_{source_frame:05d}.jpg").write_bytes(jpeg.tobytes())
    with open(labels, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, restval="")
        writer.writeheader()
        writer.writerows({"clip": video.name, "phase": phase} for phase in PHASES)
    return labels


def _number(text: str | None, where: str) -> float | None:
    """Read one cell. Blank or NA means the joint could not be seen."""
    text = (text or "").strip()
    if text.upper() in ("", "NA"):
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{where}: '{text}' is not a number") from None


def read_labels(path: Path, size: tuple[int, int] | None = None) -> list[LabelledFrame]:
    """Read a filled-in template, refusing anything that looks like a typing mistake.

    `size` is the (width, height) of the clip; points outside it are refused.
    """
    # utf-8-sig also accepts the invisible mark Excel puts at the start of a file.
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    labelled: list[LabelledFrame] = []
    for row in rows:
        phase = (row["phase"] or "").strip()
        if not phase and not any(row[column] for column in COLUMNS):
            continue  # a blank line at the end
        if phase not in PHASES:
            raise ValueError(f"{path}: unknown phase '{phase}'")
        if any(phase == other.phase for other in labelled):
            raise ValueError(f"{path}: phase '{phase}' appears twice")

        joints = {}
        for joint in JOINTS:
            where = f"{path}, {phase}, {joint}"
            x, y = (_number(row[f"{joint}_{axis}"], where) for axis in "xy")
            if (x is None) != (y is None):
                raise ValueError(f"{where}: fill in both x and y, or neither")
            if x is None or y is None:
                continue
            if x < 0 or y < 0 or (size and (x >= size[0] or y >= size[1])):
                raise ValueError(f"{where}: ({x:g}, {y:g}) is outside the image")
            joints[joint] = Keypoint(x, y, 1.0)

        frame = _number(row["source_frame"], f"{path}, {phase}, source_frame")
        if frame is None:
            if joints:
                raise ValueError(f"{path}, {phase}: joints are filled in but source_frame is not")
            continue  # this phase has not been labelled
        if frame < 0 or frame != int(frame):
            raise ValueError(f"{path}, {phase}: source_frame must be a whole number")
        labelled.append(LabelledFrame((row["clip"] or "").strip(), phase, int(frame), joints))

    if not labelled:
        raise ValueError(f"{path}: nothing has been labelled yet")
    return labelled
