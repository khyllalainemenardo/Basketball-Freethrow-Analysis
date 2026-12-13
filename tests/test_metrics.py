import pytest

from freethrow.metrics import bias, common_keys, coverage, mae, normalized_error, rmse
from freethrow.pose import Keypoint

REFERENCE = {1: 100.0, 2: 100.0, 3: 100.0, 4: None}
MODEL_A = {1: 103.0, 2: 96.0, 3: None, 4: 90.0}
MODEL_B = {1: 101.0, 2: None, 3: 150.0, 4: 90.0}


def test_errors():
    keys = common_keys(REFERENCE, MODEL_A)
    assert keys == {1, 2}
    assert mae(REFERENCE, MODEL_A, keys) == pytest.approx(3.5)
    assert rmse(REFERENCE, MODEL_A, keys) == pytest.approx(12.5**0.5)
    assert bias(REFERENCE, MODEL_A, keys) == pytest.approx(-0.5)


def test_models_are_compared_on_shared_observations_only():
    assert common_keys(REFERENCE, MODEL_A, MODEL_B) == {1}


def test_coverage_ignores_frames_without_a_valid_reference():
    assert coverage(REFERENCE, MODEL_A) == pytest.approx(200 / 3)


def test_no_pairs_is_an_error_not_a_perfect_score():
    with pytest.raises(ValueError):
        mae(REFERENCE, MODEL_A, set())


def test_normalized_error():
    assert normalized_error(Keypoint(0, 0, 1), Keypoint(3, 4, 1), 100) == pytest.approx(0.05)


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="scale"):
        normalized_error(Keypoint(0, 0, 1), Keypoint(1, 1, 1), scale)
