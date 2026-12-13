"""Optional approved ranges are validated and never replace the 2D reference."""

import pytest

from freethrow import benchmarks

HEADER = (
    "metric,phase,view,min_deg,max_deg,source,citation,approval_code,approved_at,notes\n"
)
ROWS = (
    "elbow_angle,set,side,150,180,PE department,Smith 2020,APP-1,2026-01-01,\n"
    "knee_flexion,lowest_knee_bend,side,0,45,PE department,Smith 2020,APP-1,2026-01-01,\n"
)


def parse(text):
    return benchmarks._parse(text.encode())


def test_valid_benchmark_is_read():
    result = parse(HEADER + ROWS)
    assert len(result.ranges) == 2
    assert result.citations == ("Smith 2020",)
    assert result.approval_codes == ("APP-1",)
    assert result.ranges[0].minimum == 150 and result.ranges[0].maximum == 180


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("elbow_angle,set,side,150,180,PE,,APP-1,,\n", "citation"),
        ("elbow_angle,set,side,150,180,PE,Smith,,,\n", "approval_code"),
        ("jump_angle,set,side,150,180,PE,Smith,APP-1,,\n", "metric"),
        ("elbow_angle,jump,side,150,180,PE,Smith,APP-1,,\n", "phase"),
        ("elbow_angle,set,top,150,180,PE,Smith,APP-1,,\n", "view"),
        ("elbow_angle,set,side,180,150,PE,Smith,APP-1,,\n", "greater"),
        ("elbow_angle,set,side,NaN,180,PE,Smith,APP-1,,\n", "finite"),
    ],
)
def test_bad_benchmark_rows_are_refused(row, message):
    with pytest.raises(ValueError, match=message):
        parse(HEADER + row)


def test_duplicate_range_is_refused():
    with pytest.raises(ValueError, match="duplicate"):
        parse(HEADER + ROWS.splitlines()[0] + "\n" + ROWS.splitlines()[0] + "\n")


def test_empty_benchmark_is_refused():
    with pytest.raises(ValueError, match="no ranges"):
        parse(HEADER)


def test_store_list_load_and_tamper_check(tmp_path):
    meta = benchmarks.store(tmp_path, (HEADER + ROWS).encode())
    assert meta["kind"] == "experimental-approved-ranges"
    assert [item["id"] for item in benchmarks.list_all(tmp_path)] == [meta["id"]]
    benchmark, loaded = benchmarks.load(tmp_path, meta["id"])
    assert loaded["sha256"] == benchmark.sha256
    assert benchmarks.saved_path(tmp_path, meta["id"]).is_file()
    (tmp_path / "benchmarks" / meta["id"] / "ranges.csv").write_text(HEADER + ROWS.replace("150,180", "100,180"))
    with pytest.raises(ValueError, match="changed"):
        benchmarks.load(tmp_path, meta["id"])


def test_apply_marks_within_outside_and_na():
    benchmark = parse(HEADER + ROWS)
    settings = {"view": "side"}
    rows = [
        {"run_id": "r", "measure": "elbow_angle", "phase": "set", "unit": "deg", "estimate": 170},
        {"run_id": "r", "measure": "elbow_angle", "phase": "set", "unit": "deg", "estimate": 100},
        {"run_id": "r", "measure": "knee_flexion", "phase": "set", "unit": "deg", "estimate": 20},
        {"run_id": "r", "measure": "elbow_angle", "phase": "set", "unit": "deg", "estimate": None},
        {"run_id": "r", "measure": "wrist_distance", "phase": "set", "unit": "px", "estimate": 3},
    ]
    summary = [{"run_id": "r", "measure": "elbow_angle"}]
    benchmarks.apply(rows, summary, benchmark, settings)

    assert rows[0]["within_reference"] is True
    assert rows[0]["reference_min"] == 150 and rows[0]["reference_max"] == 180
    assert rows[1]["within_reference"] is False
    assert rows[2]["within_reference"] is None
    assert rows[3]["within_reference"] is None
    assert rows[4]["reference_min"] is None
    assert summary[0]["reference_n"] == 2
    assert summary[0]["within_reference_n"] == 1
    assert summary[0]["outside_reference_n"] == 1


def test_other_view_has_no_comparison():
    benchmark = parse(HEADER + ROWS)
    rows = [
        {"run_id": "r", "measure": "elbow_angle", "phase": "set", "unit": "deg", "estimate": 170}
    ]
    summary = [{"run_id": "r", "measure": "elbow_angle"}]
    benchmarks.apply(rows, summary, benchmark, {"view": "front"})
    assert rows[0]["within_reference"] is None
    assert summary[0]["reference_n"] == 0
