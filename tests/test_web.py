"""The website, with a fake pose model so no download is needed."""

import json
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import freethrow.run
from freethrow.pose import JOINTS, Keypoint
from freethrow.web import jobs
from freethrow.web.server import create_app

GOOD = {"hand": "right", "consent": "true"}


class FakePose:
    name = "fake"
    gate = threading.Event()

    def infer(self, image, time_ms):
        self.gate.wait(10)
        return {f"right_{joint}": Keypoint(50, 10 * i, 0.9) for i, joint in enumerate(JOINTS)}

    def close(self):
        pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(freethrow.run.ADAPTERS, "mediapipe", FakePose)
    FakePose.gate.set()
    import secrets
    from freethrow.registry import Registry
    password=secrets.token_urlsafe()
    Registry(tmp_path/"web").add_user("testResearcher","researcher",password)
    with TestClient(create_app(tmp_path / "web"), base_url="http://127.0.0.1") as client:
        assert client.post("/api/login", json={"code":"testResearcher","password":password}).status_code==200
        protocol=client.post("/api/protocols",json=dict(study="study",description="Synthetic",
            views=["side","unspecified","front"],fps=["native","30"],thresholds={"mediapipe":0.5,"movenet":0.5},locked=True)).json()
        assert client.post("/api/participants",json=dict(code="P",hand="right",cohort="pilot",consent_date="2025-01-01")).status_code==201
        assert client.post("/api/trials",json=dict(code="T",participant="P",protocol=protocol["id"],outcome="unknown")).status_code==201
        yield client


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (100, 80))
    for _ in range(6):
        writer.write(np.zeros((80, 100, 3), np.uint8))
    writer.release()
    return path.read_bytes()


def send(client, content, name="my shot.mp4", headers=None, **data):
    return client.post("/api/runs", files={"file": (name, content)}, data={"trial":"T","quality":"true",**data}, headers=headers)


def wait(client, job_id):
    for _ in range(200):
        status = client.get(f"/api/runs/{job_id}").json()
        if status["state"] in ("done", "failed"):
            return status
        time.sleep(0.02)
    pytest.fail("The job did not finish")


def test_upload_to_result_to_delete(client, clip):
    response = send(client, clip, **GOOD)
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert wait(client, job_id)["state"] == "done"

    result = client.get(f"/api/runs/{job_id}/result").json()
    assert result["settings"]["clip"] == "T_unspecified.mp4"
    assert [frame["frame"] for frame in result["frames"]] == [0, 1, 2, 3, 4, 5]
    assert result["frames"][0]["joints"]["shoulder"] == [50, 0]
    assert client.get(f"/api/runs/{job_id}/clip").content == clip
    assert client.get(f"/api/runs/{job_id}/measurements.csv").text.startswith("source_frame")
    assert [run["id"] for run in client.get("/api/runs").json()] == [job_id]

    assert client.delete(f"/api/runs/{job_id}").status_code == 204
    assert client.get("/api/runs").json() == []
    assert client.get(f"/api/runs/{job_id}").status_code == 404


@pytest.mark.parametrize(
    ("name", "content", "data", "message"),
    [
        ("a.mp4", None, {"hand": "right"}, "consent"),
        ("a.mp4", None, {"hand": "right", "consent": "false"}, "consent"),
        ("a.txt", None, GOOD, "MP4 or MOV"),
        ("a.mp4", b"not a video", GOOD, "could not be read"),
    ],
)
def test_bad_uploads_are_refused_and_not_kept(
    client, clip, tmp_path, name, content, data, message
):
    response = send(client, content or clip, name, **data)
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert not list(tmp_path.glob("web/*"))


def test_too_large_upload_is_refused(client, clip, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_BYTES", 10)
    assert send(client, clip, **GOOD).status_code == 422
    assert not list(tmp_path.glob("web/*"))


def test_failure_gives_the_reason(client, clip, monkeypatch):
    def broken(self, image, time_ms):
        raise RuntimeError("model broke")

    monkeypatch.setattr(FakePose, "infer", broken)
    status = wait(client, send(client, clip, **GOOD).json()["id"])
    assert (status["state"], status["error"]) == ("failed", "model broke")
    assert client.get(f"/api/runs/{status['id']}/result").status_code == 409


def test_retry_is_a_new_run_and_keeps_the_failed_one(client, clip, monkeypatch, tmp_path):
    original = FakePose.infer
    monkeypatch.setattr(FakePose, "infer", lambda self, image, time_ms: (_ for _ in ()).throw(RuntimeError("model broke")))
    failed = wait(client, send(client, clip, **GOOD).json()["id"])
    assert client.post(f"/api/runs/{failed['id']}/retry", headers={"origin": "http://evil.example"}).status_code == 403
    monkeypatch.setattr(FakePose, "infer", original)
    response = client.post(f"/api/runs/{failed['id']}/retry")
    assert response.status_code == 202
    retried = wait(client, response.json()["id"])
    assert retried["id"] != failed["id"] and retried["retry_of"] == failed["id"]
    assert retried["state"] == "done"
    # The failed run and its reason stay on record (NFR-R01).
    again = client.get(f"/api/runs/{failed['id']}").json()
    assert (again["state"], again["error"]) == ("failed", "model broke")
    assert client.post(f"/api/runs/{retried['id']}/retry").status_code == 409
    from freethrow.registry import Registry
    with Registry(tmp_path / "web").connection() as db:
        row = db.execute("SELECT video, retry_of FROM runs WHERE id=?", (retried["id"],)).fetchone()
        first = db.execute("SELECT video FROM runs WHERE id=?", (failed["id"],)).fetchone()
    assert row["retry_of"] == failed["id"] and row["video"] == first["video"]


def test_waiting_clip_is_analysed_after_a_restart(client, clip, tmp_path):
    job_id = wait(client, send(client, clip, **GOOD).json()["id"])["id"]
    folder = tmp_path / "web" / job_id
    # As if the website stopped before the job started: only the clip and job.json exist.
    for path in folder.iterdir():
        if path.name != "job.json" and not path.name.startswith("clip."):
            path.unlink()
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    job.pop("started")
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    restarted = jobs.Jobs(tmp_path / "web")
    try:
        assert restarted.resume() == [job_id]
        for _ in range(200):
            if restarted.status(job_id)["state"] == "done":
                break
            time.sleep(0.02)
        assert restarted.status(job_id)["state"] == "done"
    finally:
        restarted.close()


def test_running_clip_cannot_be_deleted(client, clip):
    FakePose.gate.clear()
    job_id = send(client, clip, **GOOD).json()["id"]
    assert client.delete(f"/api/runs/{job_id}").status_code == 409
    FakePose.gate.set()
    assert wait(client, job_id)["state"] == "done"


def test_closing_the_website_marks_the_clip_as_failed(client, clip, tmp_path):
    job_id = send(client, clip, **GOOD).json()["id"]
    wait(client, job_id)
    (tmp_path / "web" / job_id / "run.json").unlink()
    assert "closed before" in jobs.Jobs(tmp_path / "web").status(job_id)["error"]


def test_other_websites_are_refused(client, clip):
    assert send(client, clip, headers={"origin": "http://evil.example"}, **GOOD).status_code == 403
    assert client.get("/api/runs", headers={"host": "evil.example"}).status_code == 400


def test_home_page_loads(client):
    assert "Free-Throw Analysis" in client.get("/").text


def test_origin_on_delete_and_frame_preview(client, clip):
    response = send(client, clip, headers={"origin": "http://127.0.0.1"}, **GOOD)
    job_id = response.json()["id"]
    assert wait(client, job_id)["state"] == "done"
    route = f"/api/runs/{job_id}"
    jpeg = client.get(route + "/frames/2.jpg")
    assert jpeg.status_code == 200 and jpeg.headers["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(jpeg.content, np.uint8), cv2.IMREAD_COLOR).shape == (80, 100, 3)
    assert jpeg.headers["cache-control"] == "no-store"
    assert jpeg.headers["cross-origin-resource-policy"] == "same-origin"
    assert client.get(route + "/frames/6.jpg").status_code == 404
    for origin in ("null", "https://127.0.0.1", "http://127.0.0.1:9999"):
        assert client.delete(route, headers={"origin": origin}).status_code == 403
    assert client.get(route).status_code == 200
    assert client.delete(route, headers={"origin": "http://127.0.0.1"}).status_code == 204


def test_threshold_round_trip_and_analysis_provenance(client, clip, tmp_path, monkeypatch):
    import csv
    import hashlib
    import json

    from freethrow.compare import load_run
    from freethrow.labels import write_template
    from freethrow.run import analyze_clip

    def boundary(self, image, time_ms):
        joints = {f"right_{name}": Keypoint(50, 10 * i, 0.9) for i, name in enumerate(JOINTS)}
        confidence = 0.49999999 if time_ms == 0 else 0.5
        joints["right_wrist"] = Keypoint(99.9999999, 20, confidence)
        return joints

    monkeypatch.setattr(FakePose, "infer", boundary)
    job_id = send(client, clip, **GOOD).json()["id"]
    assert wait(client, job_id)["state"] == "done"
    url = f"/api/runs/{job_id}"
    result = client.get(url + "/result").json()
    rows = list(csv.DictReader(client.get(url + "/keypoints.csv").text.splitlines()))
    wrists = [row for row in rows if row["joint"] == "right_wrist"]
    assert [row["usable"] for row in wrists[:2]] == ["0", "1"]
    assert float(wrists[0]["confidence"]) == 0.49999999
    assert float(wrists[1]["x_px"]) == 99.9999999
    first, second = result["frames"][:2]
    assert "wrist" not in first["joints"] and first["angles"]["elbow_angle"] is None
    assert second["joints"]["wrist"] == [99.9999999, 20] and second["angles"]["elbow_angle"] is not None
    folder = tmp_path / "web" / job_id
    loaded = load_run(folder)
    assert "wrist" not in loaded.joints[0] and "wrist" in loaded.joints[1]
    settings = json.loads((folder / "run.json").read_text())
    assert settings["source_sha256"] == hashlib.sha256(clip).hexdigest()
    assert settings["run_id"] and settings["model"] == "fake" and settings["min_confidence"] == 0.5
    assert settings["hand"] == "right" and settings["analysed_fps"] == 30
    original = (folder / "keypoints.csv").read_bytes()
    with pytest.raises(ValueError, match="already exist"):
        analyze_clip(folder / "clip.mp4", folder, hand="left")
    assert (folder / "keypoints.csv").read_bytes() == original
    template = write_template(folder / "clip.mp4", "A", tmp_path / "labels", "right")
    with template.open() as stream:
        label = next(csv.DictReader(stream))
    assert label["source_sha256"] == settings["source_sha256"] and label["hand"] == "right"
    assert (label["width"], label["height"]) == ("100", "80")
    different = tmp_path / "different.mp4"
    different.write_bytes(clip + b"different source bytes")
    with pytest.raises(ValueError, match="different or unverified source"):
        write_template(different, "B", tmp_path / "labels", "right")


def test_preview_uses_original_indices_after_downsampling(client, tmp_path):
    path = tmp_path / "levels.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (100, 80))
    assert writer.isOpened()
    for level in (10, 50, 90, 130, 170, 210):
        writer.write(np.full((80, 100, 3), level, np.uint8))
    writer.release()
    job_id = send(client, path.read_bytes(), fps="30", **GOOD).json()["id"]
    assert wait(client, job_id)["state"] == "done"
    route = f"/api/runs/{job_id}/frames"
    assert client.get(route + "/1.jpg").status_code == 404
    for source, expected in ((0, 10), (2, 90), (4, 170)):
        response = client.get(f"{route}/{source}.jpg")
        assert response.status_code == 200
        decoded = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.mean(decoded) == pytest.approx(expected, abs=6)
