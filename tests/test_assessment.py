from types import SimpleNamespace

import pytest

from freethrow import benchmarks
from freethrow.assessment import HEIGHT, WRIST, assess, extra_measures, release_event
from freethrow.compare import Run
from freethrow.labels import LabelledFrame
from freethrow.pose import Keypoint
from freethrow.web.research import comparison_report


def point(x, y):
    return Keypoint(x, y, 1)


def fixture_run(angles=(120, 160, 155)):
    joints = {
        i: {
            "shoulder": point(5, 60),
            "elbow": point(10, 50),
            "wrist": point(10, 40 - i),
            "index": point(20, 40 - i),
        }
        for i in range(len(angles))
    }
    settings = dict(
        run_id="synthetic",
        model="fixture",
        hand="right",
        view="side",
        width=100,
        height=100,
        analysed_fps=30,
        source_fps=30,
        frame_step=1,
        clip="fixture",
    )
    from freethrow.measurements import measure

    measurements = {
        i: measure(joints[i]) | {"elbow_angle": a} for i, a in enumerate(angles)
    }
    return Run(settings, {i: i * 1000 / 30 for i in joints}, measurements, joints)


def test_geometry_and_same_frame_reference():
    run = fixture_run()
    joints = run.joints[0]
    assert extra_measures(joints, "side", 100, 90) == {WRIST: 90, HEIGHT: 0.4}
    assert extra_measures(joints, "side", 100)[HEIGHT] is None
    straight = joints | {"index": point(10, 30)}
    assert extra_measures(straight, "side", None) == {WRIST: 0, HEIGHT: None}
    assert extra_measures(joints, "front", 100)[WRIST] is None
    assert (
        extra_measures(joints | {"index": joints["wrist"]}, "side", 100)[WRIST] is None
    )
    ref = SimpleNamespace(frames=[LabelledFrame("fixture", "release", 0, straight)])
    rows, summary = comparison_report([run], ref, 100)
    wrist = next(r for r in rows if r["measure"] == WRIST)
    assert (wrist["reference"], wrist["estimate"], wrist["error"]) == (0, 90, 90)
    del joints["index"]
    _, summary = comparison_report([run], ref, 100)
    wrist = next(r for r in summary if r["measure"] == WRIST)
    assert (wrist["eligible"], wrist["unavailable"], wrist["common_n"]) == (1, 1, 0)


def test_elbow_height_is_measured_from_the_calibrated_floor_line():
    """SRS NFR-R04: height above the image floor line as a share of standing height."""
    elbow = {"elbow": point(10, 50)}
    # Floor at y=250, standing height 200 px: the elbow is 200 px above the floor.
    assert extra_measures(elbow, "front", 200, 250)[HEIGHT] == pytest.approx(1.0)
    assert extra_measures({"elbow": point(10, 150)}, "front", 200, 250)[HEIGHT] == pytest.approx(0.5)
    # A missing floor line, height or elbow is NA, never a guessed value.
    for scale, floor, joints in [(200, None, elbow), (None, 250, elbow), (0, 250, elbow),
                                 (200, float("nan"), elbow), (200, 250, {})]:
        assert extra_measures(joints, "front", scale, floor)[HEIGHT] is None


def test_floor_line_cancels_out_of_the_elbow_height_error():
    run = fixture_run()
    labelled = run.joints[0] | {"elbow": point(10, 40)}
    ref = SimpleNamespace(frames=[LabelledFrame("fixture", "release", 0, labelled)])
    errors = set()
    for floor in (90, 100):
        rows, _ = comparison_report([run], ref, 100, floor)
        height = next(r for r in rows if r["measure"] == HEIGHT)
        assert height["unit"] == "ratio"
        errors.add(round(height["error"], 9))
    assert errors == {-0.1}
    rows, _ = comparison_report([run], ref, 100)
    assert next(r for r in rows if r["measure"] == HEIGHT)["reference"] is None


def test_release_error_and_ambiguous_or_missing_events():
    run = fixture_run()
    ref = SimpleNamespace(
        frames=[LabelledFrame("fixture", "release", 2, run.joints[2])]
    )
    obs, timing = assess(run, ref, None, [])
    assert timing["estimated_frame"] == 1 and timing["signed_frames"] == -1
    assert timing["absolute_ms"] == pytest.approx(1000 / 30)
    assert any(r["phase"] == "estimated_release" and r["frame"] == 1 for r in obs)
    assert release_event(fixture_run((120, 160, 140, 160, 150))) is None
    del run.joints[0]["wrist"]
    assert release_event(run) is None


@pytest.mark.parametrize(
    ("column", "value"),
    [("definition", "different geometry"), ("unit", "rad"), ("status", "draft")],
)
def test_incompatible_literature_excluded(column, value):
    header = f"metric,phase,view,min_deg,max_deg,citation,approval_code,{column}\n"
    entry = benchmarks._parse(
        (header + f"elbow_angle,release,side,120,170,synthetic,test,{value}\n").encode()
    )
    run = fixture_run()
    ref = SimpleNamespace(
        frames=[LabelledFrame("fixture", "release", 1, run.joints[1])]
    )
    observations, _ = assess(run, ref, None, entry.ranges)
    assert (
        next(
            r
            for r in observations
            if r["phase"] == "release" and r["measure"] == "elbow_angle"
        )["context"]
        == "no compatible approved range"
    )
