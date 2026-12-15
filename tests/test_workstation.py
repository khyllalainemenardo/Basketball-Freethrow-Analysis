import secrets

import pytest

from freethrow.registry import Registry
from freethrow.storage import snapshot, exclusive
from freethrow.study_metrics import agreement_statistics
from test_web import client as client, clip as clip, send, wait, GOOD
from test_research import reference_csv


def login(client, code, password):
    return client.post("/api/login", json={"code": code, "password": password})


def test_roles_consent_segments_and_scope(client, clip, tmp_path):
    registry = Registry(tmp_path / "web")
    passwords = {}
    for code, role in (
        ("A", "annotator"),
        ("V", "reviewer"),
        ("C", "coach"),
        ("X", "coach"),
        ("R", "researcher"),
    ):
        passwords[code] = secrets.token_urlsafe()
        registry.add_user(code, role, passwords[code])
    assert (
        client.post(
            "/api/participants",
            json={
                "code": "P",
                "hand": "left",
                "cohort": "pilot",
                "consent_date": "2025-01-02",
            },
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/trials",
            json={
                "code": "U",
                "participant": "P",
                "protocol": 1,
                "outcome": "made",
                "coach": "C",
            },
        ).status_code
        == 201
    )
    assert (
        send(client, clip, **GOOD, view="side", min_confidence=0.7).status_code == 422
    )
    assert send(client, clip, **GOOD, first_frame=7).status_code == 422
    job = send(
        client, clip, **GOOD, trial="U", first_frame=1, last_frame=4, view="side"
    ).json()["id"]
    assert wait(client, job)["state"] == "done"
    route = "/api/research/" + job
    source = "/api/runs/" + job
    result = client.get(source + "/result").json()
    assert [r["frame"] for r in result["frames"]] == [1, 2, 3, 4]
    assert client.get(source + "/frames/0.jpg").status_code == 404
    assert client.get(route + "/frame/5").status_code == 422
    assert result["settings"]["trial_record"]["trial"] == "U"
    settings = result["settings"]
    labels = reference_csv(settings).replace(",set,0,", ",set,2,")

    def store(kind, decision=""):
        return client.post(
            route + "/references",
            files={"file": ("x.csv", labels)},
            data={"kind": kind, "code": "external", "decision": decision},
        )

    token = client.cookies.get("session")
    assert client.post("/api/logout").status_code == 200
    client.cookies.set("session", token)
    assert client.get(source + "/clip").status_code == 401
    client.cookies.clear()
    assert login(client, "A", "incorrect").status_code == 401
    assert login(client, "A", passwords["A"]).status_code == 200
    for path in (
        source + "/clip",
        source + "/result",
        source + "/keypoints.csv",
        "/api/registry",
        "/api/summary",
        "/api/runs",
    ):
        assert client.get(path).status_code == 403
    overview = client.get(route).json()
    assert overview["references"] == [] and "model" not in overview["settings"]
    assert client.get(route + "/frame/2").status_code == 200
    assert store("reviewed").status_code == 403
    assert store("independent").json()["code"] == "A"
    assert login(client, "V", passwords["V"]).status_code == 200
    assert store("reviewed").status_code == 422
    assert login(client, "R", passwords["R"]).status_code == 200
    ref = store("reviewed", "External fixture review").json()["id"]
    too_low = client.post(
        route + "/evaluations",
        json={"reference": ref, "participant_height_px": 80, "floor_y_px": 10_000},
    )
    assert too_low.status_code in (400, 422)
    report = client.post(
        route + "/evaluations",
        json={"reference": ref, "participant_height_px": 80, "floor_y_px": 80},
    ).json()
    assert report["assessment"]["version"] == 2
    assert report["assessment"]["floor_y_px"] == 80
    assert any(
        r["normalized_pixel_error"] == pytest.approx(r["error"] / 80)
        for r in report["rows"]
        if r["unit"] == "px" and r["error"] is not None
    )
    path = route + "/coach-report?evaluation=" + report["id"]
    assert login(client, "C", passwords["C"]).status_code == 200
    assert (
        client.get(path).status_code == 200
        and len(client.get("/api/tasks").json()) == 1
    )
    assert client.get(source + "/clip").status_code == 403
    assert login(client, "X", passwords["X"]).status_code == 200
    assert client.get(path).status_code == 403
    assert login(client, "R", passwords["R"]).status_code == 200
    assert client.get("/api/summary?study=study").json()[0]["participants"] == 1
    assert client.post("/api/participants/P/withdraw").status_code == 200
    assert send(client, clip, **GOOD, trial="U").status_code == 422
    assert (
        client.get(source + "/clip").status_code == 403
        and client.get("/api/summary").json() == []
    )
    assert client.delete(source).status_code == 204
    with registry.connection() as db:
        assert (
            db.execute("SELECT count(*) FROM audit WHERE action='DELETE'").fetchone()[0]
            == 1
        )


def test_offline_backup_and_restore(tmp_path):
    root = tmp_path / "live" / "web"
    registry = Registry(root)
    registry.add_user("R", "researcher", secrets.token_urlsafe())
    root.mkdir()
    (root / "synthetic.csv").write_text("angle\n90\n")
    backup = tmp_path / "backup"
    with exclusive(root), pytest.raises(ValueError, match="Close"):
        snapshot(root, backup)
    snapshot(root, backup)
    snapshot(backup, tmp_path / "restored", True)
    rebuilt = Registry(tmp_path / "restored" / "web")
    with rebuilt.connection() as db:
        assert db.execute("SELECT code FROM users").fetchone()[0] == "R"
    assert (tmp_path / "restored/web/synthetic.csv").read_bytes() == (
        root / "synthetic.csv"
    ).read_bytes()
    with pytest.raises(ValueError, match="new destination"):
        snapshot(backup, tmp_path / "restored", True)
    (backup / "web" / "synthetic.csv").write_text("altered")
    with pytest.raises(ValueError, match="checksum"):
        snapshot(backup, tmp_path / "bad", True)


def test_absolute_agreement_known_values():
    assert agreement_statistics([(1, 1), (2, 2), (4, 4)])["icc_a1"] == 1
    d = agreement_statistics([(1, 2), (2, 3), (3, 4)])
    assert d["icc_a1"] == pytest.approx(2 / 3)
    assert d["bias"] == d["lower_loa"] == d["upper_loa"] == 1
    assert agreement_statistics([(1, 1), (1, 1)])["icc_a1"] is None
    assert agreement_statistics([(1, 2)])["upper_loa"] is None


def test_locked_versions_and_identical_source_retries(client, clip):
    unlocked = client.post("/api/protocols",json=dict(study="study",description="new",
        views=["side"],fps=["native"],thresholds={"mediapipe":0.5},locked=False)).json()
    trial=dict(code="second",participant="P",protocol=unlocked["id"],outcome="unknown")
    assert client.post("/api/trials",json=trial).status_code==422
    assert client.post(f"/api/protocols/{unlocked['id']}/lock").status_code==200
    assert client.post("/api/trials",json=trial).status_code==201
    assert unlocked["version"]==2
    a=send(client,clip,trial="second",view="side",**GOOD).json()["id"]
    assert wait(client,a)["state"]=="done"
    b=send(client,clip,trial="second",view="side",**GOOD).json()["id"]
    assert a!=b and wait(client,b)["state"]=="done"
    assert send(client,clip+b"different",trial="second",view="side",**GOOD).status_code==422
    assert client.get("/api/runs/"+a+"/result").json()["frames"]==client.get("/api/runs/"+b+"/result").json()["frames"]
