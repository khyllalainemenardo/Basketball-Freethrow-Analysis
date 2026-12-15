"""Compare two annotators' labels of the same clip before making a reference (FR-09).

Neither annotator is treated as correct: every number here is a difference
between two people, not an error.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from freethrow.labels import PHASES, LabelFile, check_identity, read_label_file
from freethrow.measurements import METRICS, measure
from freethrow.pose import ANNOTATION_JOINTS
from freethrow.provenance import result_directory, write_json


@dataclass(frozen=True)
class Difference:
    phase: str
    measure: str  # "frame", a joint or an angle
    unit: str
    first: str
    second: str
    size: float | None  # None when there is nothing to subtract
    note: str = ""  # why a reviewer must look at it; empty when fine


def find_differences(
    first_file: Path,
    second_file: Path,
    max_pixels: float | None = None,
    max_degrees: float | None = None,
) -> list[Difference]:
    first, second, _ = _label_pair(first_file, second_file)
    return _differences(first, second, max_pixels, max_degrees)


def _label_pair(first_file: Path, second_file: Path) -> tuple[LabelFile, LabelFile, str]:
    if first_file.resolve() == second_file.resolve():
        raise ValueError("Give two different label files")
    first = read_label_file(first_file)
    second = read_label_file(second_file, first.size)
    if first.size is None and second.size:
        first = read_label_file(first_file, second.size)
    identity = check_identity(first.source_sha256, second.source_sha256, first.hand, second.hand)
    return first, second, identity


def _differences(first_labels: LabelFile, second_labels: LabelFile,
                 max_pixels: float | None, max_degrees: float | None) -> list[Difference]:
    for limit in (max_pixels, max_degrees):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            raise ValueError("Agreement limits must be finite and nonnegative")
    first, second = ({r.phase: r for r in labels.frames} for labels in (first_labels, second_labels))
    clips = {label.clip for label in (*first.values(), *second.values())}
    if len(clips) > 1:
        raise ValueError(f"The labels are for different clips: {', '.join(sorted(clips))}")

    def too_large(size: float, limit: float | None) -> str:
        return "over the limit" if limit is not None and size > limit else ""

    found = []
    for phase in PHASES:
        a, b = first.get(phase), second.get(phase)
        if a is None or b is None:
            if a is not b:
                frames = ("NA" if x is None else str(x.source_frame) for x in (a, b))
                found.append(Difference(phase, "frame", "frames", *frames, None, "labelled by one"))
            continue

        gap = abs(a.source_frame - b.source_frame)
        found.append(
            Difference(phase, "frame", "frames", str(a.source_frame), str(b.source_frame), gap,
                       "different frames; joints not compared" if gap else "")
        )  # fmt: skip
        if gap:
            # The player moved in between, so the joints are not the same positions.
            continue

        for joint in ANNOTATION_JOINTS:
            p, q = a.joints.get(joint), b.joints.get(joint)
            if p is None and q is None:
                continue
            texts = ("NA" if k is None else f"{k.x:g} {k.y:g}" for k in (p, q))
            if p is None or q is None:
                found.append(Difference(phase, joint, "px", *texts, None, "seen by one"))
            else:
                size = math.hypot(p.x - q.x, p.y - q.y)
                found.append(
                    Difference(phase, joint, "px", *texts, size, too_large(size, max_pixels))
                )

        angles_a, angles_b = measure(a.joints), measure(b.joints)
        for metric in METRICS:
            x, y = angles_a[metric], angles_b[metric]
            if x is not None and y is not None:
                size = abs(x - y)
                found.append(
                    Difference(phase, metric, "deg", f"{x:.1f}", f"{y:.1f}", size,
                               too_large(size, max_degrees))
                )  # fmt: skip
    return found


def _table(title: str, names: tuple[str, ...], differences: list[Difference]) -> list[str]:
    lines = [f"{title:<24}{'n':>3}{'Mean':>8}{'Worst':>8}"]
    for name in names:
        sizes = [d.size for d in differences if d.measure == name and d.size is not None]
        if sizes:
            lines.append(f"{name:<24}{len(sizes):>3}{sum(sizes) / len(sizes):>8.1f}{max(sizes):>8.1f}")
        else:
            lines.append(f"{name:<24}{0:>3}{'NA':>8}{'NA':>8}")
    return lines


def agree_files(
    first_file: Path, second_file: Path, max_pixels: float | None, max_degrees: float | None
) -> str:
    first, second, identity = _label_pair(first_file, second_file)
    differences = _differences(first, second, max_pixels, max_degrees)
    a, b = first_file.stem, second_file.stem

    with result_directory(first_file.parent / "agreement") as (staging, destination):
        out = destination / f"{a}_vs_{b}.csv"
        write_json(staging / "agreement.json", {
            "agreement_id": destination.name, "first": first.record(first_file),
            "second": second.record(second_file), "identity_check": identity,
            "max_pixels": max_pixels, "max_degrees": max_degrees,
        })
        with open(staging / out.name, "x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["phase", "measure", "unit", "first", "second", "difference", "note"])
            for d in differences:
                size = "NA" if d.size is None else f"{d.size:.2f}"
                writer.writerow([d.phase, d.measure, d.unit, d.first, d.second, size, d.note])

    lines = [f"First: {first_file}", f"Second: {second_file}", identity, ""]
    lines.append(f"{'Frame chosen':<24}{'First':>8}{'Second':>8}{'Gap':>6}")
    for d in differences:
        if d.measure == "frame":
            gap = "NA" if d.size is None else f"{d.size:.0f}"
            lines.append(f"{d.phase:<24}{d.first:>8}{d.second:>8}{gap:>6}")
    lines += ["", *_table("Joint gap (pixels)", ANNOTATION_JOINTS, differences)]
    lines += ["", *_table("Angle gap (degrees)", METRICS, differences), ""]

    to_settle = [d for d in differences if d.note]
    if to_settle:
        lines.append(f"To settle ({len(to_settle)}):")
        for d in to_settle:
            size = "" if d.size is None or d.measure == "frame" else f", {d.size:.1f} {d.unit}"
            lines.append(f"  {d.phase}, {d.measure}: {d.first} / {d.second}{size} ({d.note})")
    else:
        lines.append("To settle: nothing was flagged")
    unset = [name for name, limit in (("--max-pixels", max_pixels), ("--max-degrees", max_degrees))
             if limit is None]  # fmt: skip
    if unset:
        lines.append(f"Large gaps were not flagged for: {', '.join(unset)} (no limit given)")
    lines.append(f"Saved to: {out}")
    return "\n".join(lines)
