"""Compare one model run with one hand-labelled reference file (FR-13 to FR-15)."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from freethrow.labels import LabelledFrame, read_labels
from freethrow.measurements import METRICS, measure
from freethrow.metrics import Series, bias, common_keys, coverage, mae, rmse
from freethrow.pose import JOINTS, Keypoint


@dataclass(frozen=True)
class Run:
    settings: dict
    times_ms: dict[int, float]
    measurements: dict[int, dict[str, float | None]]
    # Shooting-side joints above the run's confidence threshold.
    joints: dict[int, dict[str, Keypoint]]


@dataclass(frozen=True)
class Comparison:
    angles: dict[str, tuple[Series, Series]]  # metric -> (reference, model), by phase
    distances: dict[str, Series]  # joint -> pixels from the label, by phase
    not_analysed: list[LabelledFrame]  # labelled frames the run skipped


def load_run(folder: Path) -> Run:
    settings_file = folder / "run.json"
    if not settings_file.exists():
        raise ValueError(f"{folder} has no run.json; run 'freethrow analyze' on the clip again")
    settings = json.loads(settings_file.read_text(encoding="utf-8"))

    times, measurements, joints = {}, {}, {}
    with open(folder / "measurements.csv", newline="") as file:
        for row in csv.DictReader(file):
            frame = int(row["source_frame"])
            measurements[frame] = {m: None if row[m] == "NA" else float(row[m]) for m in METRICS}
            times[frame] = float(row["time_ms"])
            joints[frame] = {}
    with open(folder / "keypoints.csv", newline="") as file:
        for row in csv.DictReader(file):
            hand, joint = row["joint"].split("_", 1)
            point = Keypoint(float(row["x_px"]), float(row["y_px"]), float(row["confidence"]))
            if hand == settings["hand"] and point.confidence >= settings["min_confidence"]:
                joints[int(row["source_frame"])][joint] = point
    return Run(settings, times, measurements, joints)


def compare(run: Run, labels: list[LabelledFrame]) -> Comparison:
    """Pair labels and estimates at exactly the same source frame."""
    for label in labels:
        if label.clip != run.settings["clip"]:
            raise ValueError(
                f"The labels are for '{label.clip}' but the run is for '{run.settings['clip']}'"
            )
    matched = [label for label in labels if label.source_frame in run.measurements]
    # Both sides use the same angle formulas, so only the joint positions differ.
    reference = {label.phase: measure(label.joints) for label in matched}

    angles = {
        metric: (
            {label.phase: reference[label.phase][metric] for label in matched},
            {label.phase: run.measurements[label.source_frame][metric] for label in matched},
        )
        for metric in METRICS
    }
    distances: dict[str, Series] = {}
    for joint in JOINTS:
        distances[joint] = {}
        for label in matched:
            if joint in label.joints:
                point, estimate = label.joints[joint], run.joints[label.source_frame].get(joint)
                distances[joint][label.phase] = (
                    None
                    if estimate is None
                    else math.hypot(estimate.x - point.x, estimate.y - point.y)
                )
    return Comparison(angles, distances, [label for label in labels if label not in matched])


def write_pairs(path: Path, comparison: Comparison, labels: list[LabelledFrame]) -> None:
    """Save every pair, including the ones that could not be compared and why."""

    def text(value: float | None) -> str:
        return "NA" if value is None else f"{value:.2f}"

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["phase", "source_frame", "measure", "unit", "reference", "model", "error", "status"]
        )
        for label in labels:
            start = [label.phase, label.source_frame]
            if label in comparison.not_analysed:
                writer.writerow([*start, "all", "", "NA", "NA", "NA", "frame not analysed"])
                continue
            for metric, (reference, model) in comparison.angles.items():
                expected, actual = reference[label.phase], model[label.phase]
                error = None if expected is None or actual is None else actual - expected
                status = (
                    "no label" if expected is None else "no estimate" if actual is None else "ok"
                )
                writer.writerow(
                    [*start, metric, "deg", text(expected), text(actual), text(error), status]
                )
            for joint, series in comparison.distances.items():
                distance = series.get(label.phase)
                status = (
                    "no label" if label.phase not in series
                    else "no estimate" if distance is None else "ok"
                )  # fmt: skip
                # A label is a position, so only the distance is meaningful here.
                writer.writerow([*start, f"{joint}_distance", "px", "", "", text(distance), status])


def report(comparison: Comparison) -> str:
    """Build the summary tables. n is the number of pairs behind each row."""
    lines = [f"{'Angle (degrees)':<24}{'n':>3}{'MAE':>8}{'RMSE':>8}{'Bias':>8}{'Coverage':>10}"]
    for metric, (reference, model) in comparison.angles.items():
        if not common_keys(reference):
            lines.append(f"{metric:<24}{0:>3}   no usable label")
            continue
        keys = common_keys(reference, model)
        covered = f"{coverage(reference, model):>9.0f}%"
        if keys:
            values = (f(reference, model, keys) for f in (mae, rmse, bias))
            lines.append(f"{metric:<24}{len(keys):>3}{''.join(f'{v:>8.1f}' for v in values)}{covered}")
        else:
            lines.append(f"{metric:<24}{0:>3}{'NA':>8}{'NA':>8}{'NA':>8}{covered}")

    lines += ["", f"{'Joint (pixels)':<24}{'n':>3}{'Mean':>8}{'Worst':>8}"]
    for joint, series in comparison.distances.items():
        found = [d for d in series.values() if d is not None]
        if found:
            mean = sum(found) / len(found)
            lines.append(f"{joint:<24}{len(found):>3}{mean:>8.1f}{max(found):>8.1f}")
        else:
            lines.append(f"{joint:<24}{0:>3}{'NA':>8}{'NA':>8}")
    return "\n".join(lines)


def compare_files(run_folder: Path, labels_file: Path) -> str:
    run = load_run(run_folder)
    labels = read_labels(labels_file, (run.settings["width"], run.settings["height"]))
    comparison = compare(run, labels)
    out = run_folder / f"comparison_{labels_file.stem}.csv"
    write_pairs(out, comparison, labels)

    lines = [
        f"Clip:   {run.settings['clip']}, {run.settings['model']}, {run.settings['hand']} hand",
        f"Labels: {labels_file}, {len(labels)} key frame(s)",
        "",
        report(comparison),
        "",
    ]
    for label in comparison.not_analysed:
        lines.append(
            f"Left out: {label.phase} (frame {label.source_frame}) is not in this run. "
            "It may have been dropped by --fps."
        )
    lines.append("One clip is only a check, not a study result.")
    lines.append(f"Saved to: {out}")
    return "\n".join(lines)
