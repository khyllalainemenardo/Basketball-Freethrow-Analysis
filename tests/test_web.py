"""The website, with a fake pose model so no download is needed."""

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
    with TestClient(create_app(tmp_path / "web"), base_url="http://127.0.0.1") as client:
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
    return client.post("/api/runs", files={"file": (name, content)}, data=data, headers=headers)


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
    assert result["settings"]["clip"] == "my shot.mp4"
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
