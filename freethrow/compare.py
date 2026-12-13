"""Compare one model run with one hand-labelled reference file (FR-13 to FR-15)."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from freethrow.labels import LabelledFrame, check_identity, read_label_file
from freethrow.measurements import METRICS, measure
from freethrow.metrics import Series, bias, common_keys, mae, rmse
from freethrow.pose import JOINTS, Keypoint
from freethrow.provenance import result_directory, write_json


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

    size = (settings["width"], settings["height"])
    threshold = settings["min_confidence"]
    if not 0 <= threshold <= 1:
        raise ValueError("Run contains an invalid confidence threshold")
    legacy_confidence = settings.get("schema_version", 1) < 2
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
            # Old writers rounded visibility to four decimals. At the cutoff the original
            # decision cannot be recovered. Omit ambiguous joints from scientific comparisons.
            ambiguous = legacy_confidence and point.confidence - 0.00005 < threshold <= point.confidence
            if row.get("usable") == "0":
                continue
            if hand == settings["hand"] and not ambiguous and point.usable(threshold, size):
                joints[int(row["source_frame"])][joint] = point
    for frame, angles in measurements.items():
        possible = measure(joints[frame])
        for metric, value in angles.items():
            if value is None or not 0 <= value <= 180 or possible[metric] is None:
                angles[metric] = None
    return Run(settings, times, measurements, joints)


def compare(run: Run, labels: list[LabelledFrame]) -> Comparison:
    """Pair labels and estimates at exactly the same source frame."""
    size = (run.settings["width"], run.settings["height"])
    for label in labels:
        if any(not point.usable(size=size) for point in label.joints.values()):
            raise ValueError(f"{label.phase}: invalid reference point for run dimensions {size}")
        if label.clip != run.settings["clip"]:
            raise ValueError(
                f"The labels are for '{label.clip}' but the run is for '{run.settings['clip']}'"
            )
    matched = [label for label in labels if label.source_frame in run.measurements]
    # Both sides use the same angle formulas, so only the joint positions differ.
    reference = {label.phase: measure(label.joints) for label in labels}

    angles = {
        metric: (
            {label.phase: reference[label.phase][metric] for label in labels},
            {label.phase: run.measurements[label.source_frame][metric] for label in matched},
        )
        for metric in METRICS
    }
    distances: dict[str, Series] = {}
    for joint in JOINTS:
        distances[joint] = {}
        for label in labels:
            if joint in label.joints:
                point, estimate = label.joints[joint], run.joints.get(label.source_frame, {}).get(joint)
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
            skipped = label in comparison.not_analysed
            for metric, (reference, model) in comparison.angles.items():
                expected, actual = reference[label.phase], model.get(label.phase)
                error = None if expected is None or actual is None else actual - expected
                status = (
                    "no label" if expected is None else "frame not analysed" if skipped
                    else "no estimate" if actual is None else "ok"
                )
                writer.writerow(
                    [*start, metric, "deg", text(expected), text(actual), text(error), status]
                )
            for joint, series in comparison.distances.items():
                distance = series.get(label.phase)
                status = (
                    "no label" if label.phase not in series
                    else "frame not analysed" if skipped
                    else "no estimate" if distance is None else "ok"
                )  # fmt: skip
                # A label is a position, so only the distance is meaningful here.
                writer.writerow([*start, f"{joint}_distance", "px", "", "", text(distance), status])


def coverage_counts(comparison: Comparison) -> dict[str, dict]:
    skipped_phases = {label.phase for label in comparison.not_analysed}

    def counts(eligible: set, measured: set) -> dict:
        skipped = len(eligible & skipped_phases)
        sampled = len(eligible) - skipped
        valid = len(eligible & measured)
        return {
            "eligible": len(eligible), "sampled": sampled, "measured": valid,
            "skipped": skipped, "unavailable": sampled - valid,
            "overall_percent": 100 * valid / len(eligible) if eligible else None,
            "sampled_percent": 100 * valid / sampled if sampled else None,
        }

    results = {metric: counts(common_keys(ref), common_keys(ref, model))
               for metric, (ref, model) in comparison.angles.items()}
    for joint, distances in comparison.distances.items():
        results[f"{joint}_distance"] = counts(set(distances), common_keys(distances))
    return results


def report(comparison: Comparison) -> str:
    """Error uses valid pairs. Coverage counts each eligible reference phase once per measure."""
    lines = [f"{'Angle (degrees)':<24}{'n':>3}{'MAE':>8}{'RMSE':>8}{'Bias':>8}"]
    for metric, (reference, model) in comparison.angles.items():
        keys = common_keys(reference, model)
        if keys:
            values = (f(reference, model, keys) for f in (mae, rmse, bias))
            lines.append(f"{metric:<24}{len(keys):>3}{''.join(f'{v:>8.1f}' for v in values)}")
        else:
            reason = "no usable label" if not common_keys(reference) else "no valid pair"
            lines.append(f"{metric:<24}{0:>3}      NA      NA      NA  {reason}")

    lines += ["", f"{'Joint (pixels)':<24}{'n':>3}{'Mean':>8}{'Worst':>8}"]
    for joint, series in comparison.distances.items():
        found = [d for d in series.values() if d is not None]
        if found:
            mean = sum(found) / len(found)
            lines.append(f"{joint:<24}{len(found):>3}{mean:>8.1f}{max(found):>8.1f}")
        else:
            lines.append(f"{joint:<24}{0:>3}{'NA':>8}{'NA':>8}")
    lines += ["", "Coverage by measure (unavailable = sampled eligible without a valid estimate)",
              "Measure                   Eligible Sampled Measured Skipped Unavailable Overall% Sampled%"]
    for name, row in coverage_counts(comparison).items():
        counts = [row[key] for key in ("eligible", "sampled", "measured", "skipped", "unavailable")]
        rates = ["NA" if row[key] is None else f"{row[key]:.1f}" for key in ("overall_percent", "sampled_percent")]
        lines.append(f"{name:<25}" + "".join(f"{n:>8}" for n in counts + rates))
    return "\n".join(lines)


def compare_files(run_folder: Path, labels_file: Path, reviewed_version: str | None = None) -> str:
    run = load_run(run_folder)
    reference = read_label_file(labels_file, (run.settings["width"], run.settings["height"]))
    identity = check_identity(run.settings.get("source_sha256"), reference.source_sha256,
                              run.settings.get("hand"), reference.hand)
    labels = reference.frames
    comparison = compare(run, labels)
    summary = report(comparison)
    with result_directory(run_folder / "comparisons") as (staging, destination):
        out = destination / "pairs.csv"
        write_pairs(staging / out.name, comparison, labels)
        write_json(staging / "comparison.json", {
            "comparison_id": destination.name, "run": run.settings,
            "reference": reference.record(labels_file), "reviewed_version": reviewed_version,
            "identity_check": identity, "coverage": coverage_counts(comparison),
        })
        (staging / "summary.txt").write_text(
            f"{identity}\nReference SHA-256: {reference.sha256}\n"
            f"Reviewer-declared version: {reviewed_version or 'unspecified'}\n{summary}\n",
            encoding="utf-8",
        )

    lines = [
        f"Clip:   {run.settings['clip']}, {run.settings['model']}, {run.settings['hand']} hand",
        f"Labels: {labels_file}, {len(labels)} key frame(s)",
        "",
        f"Reference identity: {identity}",
        f"Reviewer-declared version: {reviewed_version or 'unspecified'}",
        summary,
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
