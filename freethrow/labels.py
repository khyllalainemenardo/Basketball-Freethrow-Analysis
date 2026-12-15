"""Hand-labelled reference points: the blank template and reading it back (FR-07)."""

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2

from freethrow.pose import ANNOTATION_JOINTS, JOINTS, Keypoint
from freethrow.provenance import file_checksum, write_json
from freethrow.video import inspect, read_frames

PHASES = ("lowest_knee_bend", "set", "release", "follow_through")
COLUMNS = ["clip", "phase", "source_frame", *(f"{j}_{axis}" for j in JOINTS for axis in "xy")]


@dataclass(frozen=True)
class LabelledFrame:
    clip: str
    phase: str
    source_frame: int
    # Shooting-side joints. A joint the annotator could not see is absent.
    joints: dict[str, Keypoint]


@dataclass(frozen=True)
class LabelFile:
    frames: list[LabelledFrame]
    sha256: str
    source_sha256: str | None
    hand: str | None
    size: tuple[int, int] | None

    def record(self, path: Path) -> dict:
        return {"file": path.name, "sha256": self.sha256, "source_sha256": self.source_sha256,
                "hand": self.hand, "image_size": self.size}


def check_identity(
    first_hash: str | None, second_hash: str | None, first_hand: str | None, second_hand: str | None
) -> str:
    if first_hash and second_hash and first_hash != second_hash:
        raise ValueError("Source video checksums differ")
    if first_hand and second_hand and first_hand != second_hand:
        raise ValueError("Shooting sides differ")
    issues = []
    if not first_hash or not second_hash:
        issues.append("Unverified source identity (legacy or missing checksum)")
    if not first_hand or not second_hand:
        issues.append("Unverified shooting side (missing hand)")
    return ". ".join(issues) or "Source checksum and shooting side match"


def write_template(video: Path, annotator: str, folder: Path, hand: str | None = None) -> Path:
    """Share unmarked frames only when the source identity matches."""
    if not re.fullmatch(r"[\w-]+", annotator):
        raise ValueError("Use a coded annotator name with letters, digits, underscores or hyphens")
    if hand not in ("left", "right", None):
        raise ValueError("Unknown shooting hand")
    labels = folder / f"{annotator}.csv"
    if labels.exists():
        raise ValueError(f"{labels} already exists; it was not changed")
    info = inspect(video)
    metadata = {"source_sha256": file_checksum(video), "width": info.width, "height": info.height}
    folder.mkdir(parents=True, exist_ok=True)
    frames = folder / "frames"
    manifest = frames / "source.json"
    try:
        frames.mkdir()
    except FileExistsError:
        if not manifest.is_file() or json.loads(manifest.read_text()) != metadata:
            raise ValueError("Existing frames have a different or unverified source. Use a new --out folder.")
    else:
        for source_frame, _, image in read_frames(video):
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError(f"Could not save frame {source_frame}")
            (frames / f"frame_{source_frame:05d}.jpg").write_bytes(jpeg.tobytes())
        if file_checksum(video) != metadata["source_sha256"]:
            raise ValueError("Source video changed during frame extraction. Use a new --out folder.")
        pending = frames / ".pending-source.json"
        write_json(pending, metadata)
        pending.rename(manifest)
    with open(labels, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [*COLUMNS, "index_x", "index_y", *metadata, "hand"], restval="")
        writer.writeheader()
        for phase in PHASES:
            writer.writerow({"clip": video.name, "phase": phase, **metadata, "hand": hand})
    return labels


def _number(text: str | None, where: str) -> float | None:
    """Read one cell. Blank or NA means the joint could not be seen."""
    text = (text or "").strip()
    if text.upper() in ("", "NA"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{where}: '{text}' is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number")
    return value


def read_label_file(path: Path, size: tuple[int, int] | None = None) -> LabelFile:
    """Read a filled-in template, refusing anything that looks like a typing mistake.

    `size` is the (width, height) of the clip; points outside it are refused.
    """
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    missing = set(COLUMNS) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
    rows = [row for row in reader if any(row.get(column) for column in COLUMNS)]

    def metadata(column: str) -> str | None:
        values = {(row.get(column) or "").strip() for row in rows}
        if len(values) > 1:
            raise ValueError(f"{path}: inconsistent {column} across label rows")
        return next(iter(values), "") or None

    checksum, hand = metadata("source_sha256"), metadata("hand")
    if checksum and not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError(f"{path}: invalid source_sha256")
    if hand not in (None, "left", "right"):
        raise ValueError(f"{path}: invalid shooting hand")
    width, height = metadata("width"), metadata("height")
    if width or height:
        if not (width and height and width.isdecimal() and height.isdecimal()):
            raise ValueError(f"{path}: expected positive integer width and height")
        dimensions = (int(width), int(height))
        if min(dimensions) <= 0 or (size and size != dimensions):
            raise ValueError(f"{path}: incompatible image dimensions")
        size = dimensions

    # Legacy templates saved unmarked JPEGs beside the CSV, without dimension columns.
    # Use a matching frame for bounds only. A JPEG cannot prove which video was labelled.
    if not (width or height):
        for row in rows:
            frame = _number(row["source_frame"], f"{path}, source_frame")
            if frame is None or frame < 0 or not frame.is_integer():
                continue
            image_path = path.parent / "frames" / f"frame_{int(frame):05d}.jpg"
            if image_path.is_file():
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"Could not read reference frame {image_path.name}")
                dimensions = (image.shape[1], image.shape[0])
                if size and size != dimensions:
                    raise ValueError(f"{path}: incompatible reference frame dimensions")
                size = dimensions
                break

    labelled: list[LabelledFrame] = []
    for row in rows:
        phase = (row["phase"] or "").strip()
        if phase not in PHASES:
            raise ValueError(f"{path}: unknown phase '{phase}'")
        if any(phase == other.phase for other in labelled):
            raise ValueError(f"{path}: phase '{phase}' appears twice")

        joints = {}
        for joint in ANNOTATION_JOINTS:
            where = f"{path}, {phase}, {joint}"
            x, y = (_number(row.get(f"{joint}_{axis}"), where) for axis in "xy")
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
    return LabelFile(labelled, hashlib.sha256(content).hexdigest(), checksum, hand, size)


def read_labels(path: Path, size: tuple[int, int] | None = None) -> list[LabelledFrame]:
    return read_label_file(path, size).frames
