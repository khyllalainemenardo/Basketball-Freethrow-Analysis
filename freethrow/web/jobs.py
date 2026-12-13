"""Uploaded clips, and the one background worker that analyses them in turn.

Each clip gets a folder: clip.mp4 or clip.mov, job.json, and the files that
analyze_clip writes. run.json only exists when the analysis finished.
"""

import json
import logging
import secrets
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from freethrow.run import analyze_clip
from freethrow.video import frame_step, inspect

MAX_BYTES = 500 * 1024 * 1024
TYPES = {".mp4", ".mov"}

log = logging.getLogger(__name__)


class Stopped(Exception):
    """The website was closed while a clip was being analysed."""


class Jobs:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._progress: dict[str, float | None] = {}  # None = waiting; only unfinished jobs
        self._stopping = False

    def close(self) -> None:
        self._stopping = True
        self._worker.shutdown(cancel_futures=True)

    def add(self, file: BinaryIO, name: str, hand: str, fps: float | None,
            model: str = "mediapipe", view: str = "unspecified", min_confidence: float = 0.5) -> str:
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
                "consent_confirmed": True,
                "error": None,
            }
            self._write(job_id, job)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        self._progress[job_id] = None
        self._worker.submit(self._analyse, job_id, clip, job, max(1, info.frame_count // step))
        return job_id

    def _analyse(self, job_id: str, clip: Path, job: dict, expected: int) -> None:
        def on_frame(frames: int) -> None:
            if self._stopping:
                raise Stopped
            # The expected count is an estimate, so never claim 100% before the end.
            self._progress[job_id] = min(frames / expected, 0.99)

        self._progress[job_id] = 0.0
        try:
            analyze_clip(
                clip, clip.parent, hand=job["hand"], fps=job["fps"], clip_name=job["name"],
                model=job["model"], view=job["view"], min_confidence=job["min_confidence"], overlay=False, on_frame=on_frame,
            )  # fmt: skip
        except Stopped:
            pass  # status() reports it as interrupted next time
        except Exception as error:
            log.exception("Could not analyse %s", job_id)
            self._write(job_id, job | {"error": str(error) or type(error).__name__})
        finally:
            self._progress.pop(job_id, None)

    def _write(self, job_id: str, job: dict) -> None:
        (self.root / job_id / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    def status(self, job_id: str) -> dict | None:
        # Look at the progress first: a job that ends in between then shows as finished.
        running, progress = job_id in self._progress, self._progress.get(job_id)
        folder = self.root / job_id
        try:
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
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
            state, error = "failed", "The website was closed before this finished. Add it again."
        return {
            "id": job_id, "name": job["name"], "hand": job["hand"], "added": job["added"],
            "model": job.get("model", "mediapipe"), "view": job.get("view", "unspecified"),
            "state": state, "progress": progress or 0, "error": error,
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
