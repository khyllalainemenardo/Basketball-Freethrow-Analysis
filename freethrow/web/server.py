"""Web addresses of the local website. The work itself is in jobs.py and run.py."""

import json
import os
import secrets
from importlib.util import find_spec
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi import Path as UrlPart
from fastapi.responses import FileResponse, Response, JSONResponse
from freethrow.web import research
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from freethrow.assessment import WRIST, extra_measures
from freethrow import benchmarks
from freethrow.compare import load_run
from freethrow.video import frame_jpeg
from freethrow.web.jobs import Jobs

STATIC = Path(__file__).parent / "static"
JobId = Annotated[str, UrlPart(pattern="^[0-9a-f]{12}$")]


def same_site(request: Request) -> None:
    """Stop other websites open in the same browser from sending clips here."""
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        raise HTTPException(403, "Requests from other websites are not allowed")


def create_app(root: Path) -> FastAPI:
    jobs = Jobs(root)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.close()

    # No /docs page: it loads its scripts from the internet.
    app = FastAPI(title="Free-Throw Analysis", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def always_check_for_changes(request: Request, call_next):
        # Otherwise the browser may keep an old page after the code is updated.
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response

    def find(job_id: str) -> dict:
        status = jobs.status(job_id)
        if status is None:
            raise HTTPException(404, "This clip does not exist")
        return status

    def find_done(job_id: str) -> dict:
        status = find(job_id)
        if status["state"] != "done":
            raise HTTPException(409, "This clip has no results")
        return status

    @app.get("/api/models")
    def models():
        return {"mediapipe": True, "movenet": find_spec("ai_edge_litert") is not None}

    @app.get("/api/benchmarks")
    def list_benchmarks() -> list[dict]:
        return benchmarks.list_all(root)

    @app.post("/api/benchmarks", status_code=201, dependencies=[Depends(same_site)])
    def add_benchmark(request: Request, file: Annotated[UploadFile, File()]) -> dict:
        expected = os.environ.get("FREETHROW_RANGE_IMPORT_KEY")
        supplied = request.headers.get("X-Range-Import-Key", "")
        if not expected or not secrets.compare_digest(expected.encode(), supplied.encode()):
            raise HTTPException(403, "A workstation range-import key is required")
        content = file.file.read(262145)
        if len(content) > 262144:
            raise HTTPException(413, "Approved-reference CSV exceeds 256 KiB")
        return benchmarks.store(root, content)

    @app.get("/api/benchmarks/{key}/ranges.csv")
    def get_benchmark_csv(key: str) -> FileResponse:
        benchmarks.load(root, key)
        return FileResponse(
            benchmarks.saved_path(root, key), filename=f"{key}_ranges.csv"
        )

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return jobs.list()

    @app.post("/api/runs", status_code=202, dependencies=[Depends(same_site)])
    def add_run(
        file: Annotated[UploadFile, File()],
        hand: Annotated[Literal["left", "right"], Form()],
        model: Annotated[Literal["mediapipe", "movenet"], Form()] = "mediapipe",
        view: Annotated[Literal["side","oblique","front","unspecified"], Form()] = "unspecified",
        min_confidence: Annotated[float, Form(ge=0, le=1, allow_inf_nan=False)] = 0.5,
        consent: Annotated[bool, Form()] = False,
        fps: Annotated[Literal["", "30"], Form()] = "",
    ) -> dict:
        if not consent:  # FR-03: checked here too, not only in the page
            raise HTTPException(422, "Confirm the player's consent before adding the clip")
        if not models()[model]:
            raise HTTPException(422, "Install the movenet extra to enable MoveNet")
        try:
            job_id = jobs.add(file.file, file.filename or "", hand, float(fps) if fps else None, model, view, min_confidence)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        return find(job_id)

    @app.get("/api/runs/{job_id}")
    def get_run(job_id: JobId) -> dict:
        return find(job_id)

    @app.get("/api/runs/{job_id}/result")
    def get_result(job_id: JobId) -> dict:
        find_done(job_id)
        run = load_run(root / job_id)
        return {
            "settings": run.settings,
            "frames": [
                {
                    "frame": frame,
                    "time_ms": run.times_ms[frame],
                    "angles": angles,
                    "wrist_bend": extra_measures(run.joints[frame], run.settings.get("view"), None)[WRIST],
                    "joints": {name: [p.x, p.y] for name, p in run.joints[frame].items()},
                }
                for frame, angles in run.measurements.items()
            ],
        }

    @app.get("/api/runs/{job_id}/clip")
    def get_clip(job_id: JobId) -> FileResponse:
        find(job_id)
        clip = jobs.clip(job_id)
        if clip is None:
            raise HTTPException(404, "The video file is missing")
        return FileResponse(clip)

    @app.get("/api/runs/{job_id}/frames/{source_frame}.jpg")
    def get_frame(job_id: JobId, source_frame: Annotated[int, UrlPart(ge=0, le=2**31-1)]) -> Response:
        find_done(job_id)
        settings = json.loads((root / job_id / "run.json").read_text(encoding="utf-8"))
        step = settings["frame_step"]
        count = settings.get("frames_analysed")  # Older runs have no saved count.
        clip = jobs.clip(job_id)
        if clip is None or source_frame % step or (count is not None and source_frame // step >= count):
            raise HTTPException(404, "This analysed frame is unavailable")
        try:
            data = frame_jpeg(clip, source_frame)
        except ValueError:
            raise HTTPException(404, "Frame preview is unavailable") from None
        return Response(data, media_type="image/jpeg")

    @app.get("/api/runs/{job_id}/{table}.csv")
    def get_csv(job_id: JobId, table: Literal["measurements", "keypoints"]) -> FileResponse:
        name = Path(find_done(job_id)["name"]).stem
        return FileResponse(root / job_id / f"{table}.csv", filename=f"{name}_{table}.csv")

    @app.delete("/api/runs/{job_id}", status_code=204, dependencies=[Depends(same_site)])
    def delete_run(job_id: JobId) -> None:
        find(job_id)
        try:
            jobs.delete(job_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None

    @app.exception_handler(ValueError)
    async def invalid_input(request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    research.register(app, root, jobs, same_site)
    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
