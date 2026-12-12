import cv2
import numpy as np
import pytest

from freethrow.video import frame_step, inspect, read_frames


@pytest.mark.parametrize(
    ("source", "target", "step"), [(60, None, 1), (60, 60, 1), (60, 30, 2), (59.94, 30, 2)]
)
def test_frame_step(source, target, step):
    assert frame_step(source, target) == step


@pytest.mark.parametrize(("source", "target"), [(30, 60), (50, 30), (30, 0)])
def test_invalid_rates_are_refused(source, target):
    with pytest.raises(ValueError):
        frame_step(source, target)


def test_downsampling_keeps_source_frame_numbers_and_times(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (64, 48))
    for _ in range(6):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    info = inspect(path)
    assert (info.fps, info.width, info.height) == (60, 64, 48)
    frames = [(n, t) for n, t, _ in read_frames(path, step=2)]
    assert [n for n, _ in frames] == [0, 2, 4]
    assert [t for _, t in frames] == pytest.approx([0, 1000 / 30, 2000 / 30], abs=0.5)


def test_unreadable_video(tmp_path):
    with pytest.raises(ValueError):
        inspect(tmp_path / "missing.mp4")
