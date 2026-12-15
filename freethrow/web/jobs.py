"""Uploaded clips, and the one background worker that analyses them in turn.

Each clip gets a folder: clip.mp4 or clip.mov, job.json, and the files that
analyze_clip writes. run.json only exists when the analysis finished.

job.json is the durable queue (NFR-R01, SDD 2.1): a job that was still waiting
when the website stopped is queued again at the next start; one that had
started is reported as interrupted. Retrying a failed job creates a new job
with its own ID and retry_of set, so the original record is kept.
"""

import json
import logging
import secrets
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from freethrow.run import analyze_clip
from freethrow.video import frame_step, inspect

MAX_BYTES = 500 * 1024 * 1024
TYPES = {".mp4", ".mov"}

log = logging.getLogger(__name__)


def _retry(action, attempts=50, delay=0.01):
    """Run a job.json read or replace, retrying while Windows reports the file busy.

    On Windows, replacing a file fails while another thread has it open, and
    opening it fails while it is being replaced. Both clear within moments.
    """
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


class Stopped(Exception):
    """The website was closed while a clip was being analysed."""


class Jobs:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._progress: dict[str, float | None] = {}  # None = waiting; only unfinished jobs
        self._stopping = False
        self._withdrawn = set()

    def withdraw(self, ids):
        self._withdrawn.update(job for job in ids if job in self._progress)

    def close(self) -> None:
        self._stopping = True
        self._worker.shutdown(cancel_futures=True)

    def add(self, file: BinaryIO, name: str, hand: str, fps: float | None,
            model: str = "mediapipe", view: str = "unspecified", min_confidence: float = 0.5, first_frame=0, last_frame=None, trial_record=None,
            on_validated=None) -> str:
        """Save and check the clip, then queue it. Raises ValueError if it is unusable."""
        suffix = Path(name).suffix.lower()
        if suffix not in TYPES:
            raise ValueError("Choose an MP4 or MOV video")
        job_id = secrets.token_hex(6)
        folder = self.root / job_id
        folder.mkdir(parents=True)
        try:
            clip = folder / f"clip{suffix}"
            _save(file, clip)
            try:
                info = inspect(clip)
            except ValueError:
                raise ValueError("This file could not be read as a video") from None
            step = frame_step(info.fps, fps)
            job = {
                "name": name,
                "hand": hand, "model": model, "view": view, "min_confidence": min_confidence,
                "fps": fps,
                "added": datetime.now().astimezone().isoformat(timespec="seconds"),
                "consent_confirmed": True, "first_frame":first_frame, "last_frame":last_frame,
                "trial_record":trial_record,
                "error": None,
            }
            end = info.frame_count - 1 if last_frame is None else last_frame
            if not 0 <= first_frame <= end < info.frame_count or ((first_frame+step-1)//step)*step > end:
                raise ValueError("Choose a segment containing at least one sampled original frame")
            self._write(job_id, job)
            if on_validated:
                on_validated(job_id, clip, info)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self._queue(job_id, clip, job)
        return job_id

    def _queue(self, job_id: str, clip: Path, job: dict) -> None:
        self._progress[job_id] = None
        self._worker.submit(self._analyse, job_id, clip, job)

    def resume(self, allowed=lambda job_id: True) -> list[str]:
        """Queue again the jobs that were waiting when the website last stopped."""
        resumed = []
        folders = sorted(self.root.iterdir()) if self.root.exists() else []
        for folder in folders:
            try:
                job = json.loads(_retry(lambda: (folder / "job.json").read_text(encoding="utf-8")))
            except (FileNotFoundError, NotADirectoryError):
                continue
            clip = self.clip(folder.name)
            if job["error"] or job.get("started") or (folder / "run.json").exists() or clip is None:
                continue
            if not allowed(folder.name):
                self._write(folder.name, job | {"error": "Consent withdrawn before analysis"})
                continue
            self._queue(folder.name, clip, job)
            resumed.append(folder.name)
        return resumed

    def retry(self, job_id: str, on_created=None) -> str:
        """Analyse a failed clip again as a new job; the failed record is kept."""
        status = self.status(job_id)
        if status is None:
            raise ValueError("This clip does not exist")
        if status["state"] != "failed":
            raise ValueError("Only a failed clip can be retried")
        source = self.clip(job_id)
        if source is None:
            raise ValueError("The video file is missing")
        job = json.loads(_retry(lambda: (self.root / job_id / "job.json").read_text(encoding="utf-8")))
        new_id = secrets.token_hex(6)
        folder = self.root / new_id
        folder.mkdir(parents=True)
        try:
            clip = folder / source.name
            shutil.copy2(source, clip)
            job = {key: value for key, value in job.items() if key != "started"} | {
                "added": datetime.now().astimezone().isoformat(timespec="seconds"),
                "error": None, "retry_of": job_id,
            }  # fmt: skip
            if job.get("trial_record"):
                job["trial_record"] = job["trial_record"] | {"retry_of": job_id}
            self._write(new_id, job)
            if on_created:
                on_created(new_id)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self._queue(new_id, clip, job)
        return new_id

    def _analyse(self, job_id: str, clip: Path, job: dict) -> None:
        if self._stopping:
            return
        if job_id in self._withdrawn:
            self._write(job_id, job | {"error": "Consent withdrawn during analysis"})
            self._progress.pop(job_id, None)
            self._withdrawn.discard(job_id)
            return
        info = inspect(clip)
        expected = max(1, info.frame_count // frame_step(info.fps, job["fps"]))
        job = job | {"started": datetime.now().astimezone().isoformat(timespec="seconds")}
        self._write(job_id, job)
        def on_frame(frames: int) -> None:
            if job_id in self._withdrawn:
                raise ValueError("Consent withdrawn during analysis")
            if self._stopping:
                raise Stopped
            # The expected count is an estimate, so never claim 100% before the end.
            self._progress[job_id] = min(frames / expected, 0.99)

        self._progress[job_id] = 0.0
        try:
            analyze_clip(
                clip, clip.parent, hand=job["hand"], fps=job["fps"], clip_name=job["name"],
                first_frame=job["first_frame"], last_frame=job["last_frame"], trial_record=job["trial_record"],
                model=job["model"], view=job["view"], min_confidence=job["min_confidence"], overlay=False, on_frame=on_frame,
            )  # fmt: skip
        except Stopped:
            pass  # status() reports it as interrupted next time
        except Exception as error:
            log.exception("Could not analyse %s", job_id)
            self._write(job_id, job | {"error": str(error) or type(error).__name__})
        finally:
            self._progress.pop(job_id, None)
            self._withdrawn.discard(job_id)

    def _write(self, job_id: str, job: dict) -> None:
        path=self.root/job_id/"job.pending.json"
        path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        _retry(lambda: path.replace(self.root/job_id/"job.json"))

    def status(self, job_id: str) -> dict | None:
        # Look at the progress first: a job that ends in between then shows as finished.
        running, progress = job_id in self._progress, self._progress.get(job_id)
        folder = self.root / job_id
        try:
            job = json.loads(_retry(lambda: (folder / "job.json").read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        error = job["error"]
        if running:
            state = "waiting" if progress is None else "running"
        elif error:
            state = "failed"
        elif (folder / "run.json").exists():
            state = "done"
        else:
            state, error = "failed", "The website was closed before this finished. Retry it."
        return {
            "id": job_id, "name": job["name"], "hand": job["hand"], "added": job["added"],
            "model": job.get("model", "mediapipe"), "view": job.get("view", "unspecified"),
            "state": state, "progress": progress or 0, "error": error,
            "retry_of": job.get("retry_of"),
        }  # fmt: skip

    def list(self) -> list[dict]:
        folders = self.root.iterdir() if self.root.exists() else []
        found = [status for folder in folders if (status := self.status(folder.name))]
        return sorted(found, key=lambda status: status["added"], reverse=True)

    def clip(self, job_id: str) -> Path | None:
        return next((self.root / job_id).glob("clip.*"), None)

    def delete(self, job_id: str) -> None:
        if job_id in self._progress:
            raise ValueError("Wait until this clip is finished, then delete it")
        try:
            shutil.rmtree(self.root / job_id)
        except PermissionError:  # Windows refuses while the video is open
            raise ValueError("The clip is still open. Close other tabs showing it and retry") from None


def _save(file: BinaryIO, target: Path) -> None:
    size = 0
    with open(target, "wb") as out:
        while chunk := file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError(f"The video is larger than {MAX_BYTES // 1024**2} MB")
            out.write(chunk)
