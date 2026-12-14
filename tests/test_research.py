import csv
import io

from test_web import client, clip, send, wait, GOOD
from freethrow.labels import COLUMNS
from test_compare import label_row


def reference_csv(settings):
    rows = [
        label_row("set", 0, clip=settings["clip"]),
        label_row("release", 1, clip=settings["clip"]),
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, [*COLUMNS, "source_sha256", "hand"])
    writer.writeheader()
    for r in rows:
        # Keep constructed points within this test clip.
        for k in COLUMNS:
            if k.endswith(("_x", "_y")):
                r[k] = float(r[k]) / 10
        writer.writerow(r | {k: settings[k] for k in ("source_sha256", "hand")})
    return stream.getvalue()


def test_reference_to_web_evaluation(client, clip):
    job = send(client, clip, **GOOD).json()["id"]
    assert wait(client, job)["state"] == "done"
    base = "/api/research/" + job
    s = client.get(base).json()["settings"]
    text = reference_csv(s)

    def store(kind, code, content=text):
        return client.post(
            base + "/references",
            files={"file": ("x.csv", content)},
            data={"kind": kind, "code": code},
        )

    assert (
        store("reviewed", "R", text.replace(s["source_sha256"], "0" * 64)).status_code
        == 422
    )
    a, b = [store("independent", k).json()["id"] for k in ("A", "B")]
    assert client.post(base + "/agreement", json=dict(first=a, second=b)).json()[
        "differences"
    ]
    assert client.post(base + "/evaluations", json={"reference": a}).status_code == 422
    ref = store("reviewed", "reviewer").json()["id"]
    report = client.post(base + "/evaluations", json={"reference": ref}).json()
    assert report["summary"][0]["eligible"] == 2
    assert report["reference"]["id"] == ref
    assert (
        client.get(base + "/evaluations/" + report["id"] + "/pairs.csv").status_code
        == 200
    )


def test_multiple_conditions_common_pairs(client, clip, monkeypatch):
    import freethrow.run
    from test_web import FakePose
    from freethrow.pose import JOINTS, Keypoint

    class MissingWrist(FakePose):
        name = "synthetic-second"

        def infer(self, image, time_ms):
            return {
                f"right_{j}": Keypoint(50, 10 * i, 0.9)
                for i, j in enumerate(JOINTS)
                if j != "wrist" or time_ms == 0
            }

    monkeypatch.setitem(freethrow.run.ADAPTERS, "movenet", MissingWrist)
    monkeypatch.setattr("freethrow.web.server.find_spec", lambda name: True)
    # Freeze the synthetic adapter version used by this controlled comparison.
    version=client.post("/api/protocols",json=dict(study="study",description="Synthetic second model",
        views=["side","front"],fps=["native"],thresholds={"mediapipe":0.5,"movenet":0.5},locked=True)).json()
    client.post("/api/trials",json=dict(code="pair",participant="P",protocol=version["id"],outcome="unknown")).raise_for_status()
    ids = []
    for model, view in [
        ("mediapipe", "side"),
        ("movenet", "side"),
        ("movenet", "front"),
    ]:
        job = send(client, clip, model=model, view=view, trial="pair", **GOOD).json()["id"]
        assert wait(client, job)["state"] == "done"
        ids.append(job)
    base = "/api/research/" + ids[0]
    data = client.get(base).json()
    assert [c["job"] for c in data["candidates"]] == ids[1:2]
    ref = client.post(
        base + "/references",
        files={"file": ("r.csv", reference_csv(data["settings"]))},
        data={"kind": "reviewed", "code": "R"},
    ).json()["id"]

    def evaluate(other):
        return client.post(
            base + "/evaluations", json={"reference": ref, "additional_runs": [other]}
        )

    assert evaluate(ids[2]).status_code == 422
    report = evaluate(ids[1]).json()
    elbows = [s for s in report["summary"] if s["measure"] == "elbow_angle"]
    assert [s["measured"] for s in elbows] == [2, 1]
    assert [s["overall_percent"] for s in elbows] == [100, 50]
    assert [s["common_n"] for s in elbows] == [1, 1]
    assert elbows[0]["common_mae"] == elbows[1]["common_mae"]


def test_movenet_letterbox_and_coco_side_mapping():
    """Known tensor verifies inverse padding, independent of checkpoint performance."""
    import numpy as np
    from freethrow.adapters.movenet import MoveNetLightning

    class Interpreter:
        def set_tensor(self, index, tensor):
            assert tensor.shape == (1, 192, 192, 3)
            assert tensor[0, 48, 0].tolist() == [3, 2, 1]
            assert not tensor[0, 0, 0].any()

        def invoke(self):
            pass

        def get_tensor(self, index):
            output = np.zeros((1, 1, 17, 3))
            output[0, 0, 9] = [0.50, 0.25, 0.75]
            output[0, 0, 10] = [0.625, 0.75, 0.125]
            return output

    adapter = MoveNetLightning.__new__(MoveNetLightning)
    adapter.input = dict(shape=(1, 192, 192, 3), dtype=np.uint8, index=0)
    adapter.output = dict(index=1)
    adapter.model = Interpreter()
    image = np.full((100, 200, 3), (1, 2, 3), np.uint8)
    points = adapter.infer(image, 123)
    assert len(points) == 12
    assert (
        points["left_wrist"].x,
        points["left_wrist"].y,
        points["left_wrist"].confidence,
    ) == (50, 50, 0.75)
    assert (
        points["right_wrist"].x,
        points["right_wrist"].y,
        points["right_wrist"].confidence,
    ) == (150, 75, 0.125)


def test_benchmark_import_evaluation_and_coach_report(client, clip, monkeypatch):
    import secrets
    key = secrets.token_hex()
    monkeypatch.setenv("FREETHROW_RANGE_IMPORT_KEY", key)
    assert client.post("/api/benchmarks", files={"file": ("b.csv", "")}).status_code == 403
    client.headers["X-Range-Import-Key"] = key
    job = send(client, clip, view="side", **GOOD).json()["id"]
    assert wait(client, job)["state"] == "done"
    base = "/api/research/" + job
    settings = client.get(base).json()["settings"]
    ref = client.post(
        base + "/references",
        files={"file": ("r.csv", reference_csv(settings))},
        data={"kind": "reviewed", "code": "R"},
    ).json()["id"]

    header = (
        "metric,phase,view,min_deg,max_deg,source,citation,"
        "approval_code,approved_at,notes\n"
    )
    uncited = header + "elbow_angle,set,side,0,180,PE,,APP-1,,\n"
    assert (
        client.post(
            "/api/benchmarks", files={"file": ("b.csv", uncited)}
        ).status_code
        == 422
    )

    cited = header + "elbow_angle,set,side,0,180,PE,Smith 2020,APP-1,,\n"
    meta = client.post(
        "/api/benchmarks", files={"file": ("b.csv", cited)}
    ).json()
    assert [item["id"] for item in client.get("/api/benchmarks").json()] == [
        meta["id"]
    ]
    assert (
        client.get(f"/api/benchmarks/{meta['id']}/ranges.csv").status_code
        == 200
    )

    report = client.post(
        base + "/evaluations",
        json={"reference": ref, "benchmark": meta["id"]},
    ).json()
    assert report["benchmark"]["id"] == meta["id"]
    elbow = next(
        row
        for row in report["rows"]
        if row["measure"] == "elbow_angle" and row["phase"] == "set"
    )
    assert elbow["within_reference"] is True
    summary = next(
        item for item in report["summary"] if item["measure"] == "elbow_angle"
    )
    assert summary["reference_n"] >= 1

    coach = client.get(
        base + "/coach-report", params={"evaluation": report["id"]}
    ).json()
    assert coach["experimental"] is True
    assert coach["benchmark"]["id"] == meta["id"]
    assert coach["measurements"]
    assert "mae" not in coach["measurements"][0]
    assert "reference" not in coach["measurements"][0]
    assert all(row["unit"] == "deg" for row in coach["measurements"])
    assert (
        client.get(
            base + "/coach-report", params={"evaluation": "0" * 32}
        ).status_code
        == 404
    )
    assert client.get("/coach.html").status_code == 200
