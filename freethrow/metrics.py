"""Accuracy metrics comparing a model with the reference (FR-13 to FR-15, NFR-P02).

A series maps an observation key, for example (clip_id, source_frame), to a
value. None means NA. Missing estimates are never counted as zero error: they
lower coverage instead.
"""

import math
from collections.abc import Hashable, Mapping

from freethrow.pose import Keypoint

Series = Mapping[Hashable, float | None]


def _valid_keys(series: Series) -> set[Hashable]:
    return {key for key, value in series.items() if value is not None and math.isfinite(value)}


def common_keys(reference: Series, *models: Series) -> set[Hashable]:
    """Observations that the reference and ALL models measured.

    Comparing models only on these stops a model from looking better because
    it skipped the difficult frames.
    """
    return _valid_keys(reference).intersection(*(_valid_keys(m) for m in models))


def _errors(reference: Series, estimate: Series, keys: set[Hashable]) -> list[float]:
    if not keys:
        raise ValueError("No matched observations to evaluate")
    return [estimate[key] - reference[key] for key in keys]


def mae(reference: Series, estimate: Series, keys: set[Hashable]) -> float:
    errors = _errors(reference, estimate, keys)
    return sum(abs(e) for e in errors) / len(errors)


def rmse(reference: Series, estimate: Series, keys: set[Hashable]) -> float:
    errors = _errors(reference, estimate, keys)
    return math.sqrt(sum(e * e for e in errors) / len(errors))


def bias(reference: Series, estimate: Series, keys: set[Hashable]) -> float:
    """Mean signed error: positive means the model measures too high."""
    errors = _errors(reference, estimate, keys)
    return sum(errors) / len(errors)


def coverage(reference: Series, estimate: Series) -> float:
    """Percent of eligible (validly referenced) observations the model measured."""
    eligible = _valid_keys(reference)
    if not eligible:
        raise ValueError("The reference has no valid observations")
    return 100.0 * len(eligible & _valid_keys(estimate)) / len(eligible)


def normalized_error(reference: Keypoint, estimate: Keypoint, scale_px: float) -> float:
    """Keypoint distance divided by the person's size in pixels. Average it for NME."""
    if not math.isfinite(scale_px) or scale_px <= 0:
        raise ValueError("scale_px must be positive")
    if not (reference.usable() and estimate.usable()):
        raise ValueError("Keypoints must have valid pixel coordinates and confidence")
    return math.hypot(estimate.x - reference.x, estimate.y - reference.y) / scale_px
