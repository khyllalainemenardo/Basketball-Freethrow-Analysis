"""Web addresses of the local website. The work itself is in jobs.py and run.py."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi import Path as UrlPart
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from freethrow.compare import load_run
from freethrow.web.jobs import Jobs

STATIC = Path(__file__).parent / "static"
JobId = Annotated[str, UrlPart(pattern="^[0-9a-f]{12}$")]


def same_site(request: Request) -> None:
    """Stop other websites open in the same browser from sending clips here."""
    origin = request.headers.get("origin")
    if origin and origin.split("://")[-1] != request.headers.get("host"):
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

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return jobs.list()

    @app.post("/api/runs", status_code=202, dependencies=[Depends(same_site)])
    def add_run(
        file: Annotated[UploadFile, File()],
        hand: Annotated[Literal["left", "right"], Form()],
        consent: Annotated[bool, Form()] = False,
        fps: Annotated[Literal["", "30"], Form()] = "",
    ) -> dict:
        if not consent:  # FR-03: checked here too, not only in the page
            raise HTTPException(422, "Confirm the player's consent before adding the clip")
        try:
            job_id = jobs.add(file.file, file.filename or "", hand, float(fps) if fps else None)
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

    @app.get("/api/runs/{job_id}/{table}.csv")
    def get_csv(job_id: JobId, table: Literal["measurements", "keypoints"]) -> FileResponse:
        name = Path(find_done(job_id)["name"]).stem
        return FileResponse(root / job_id / f"{table}.csv", filename=f"{name}_{table}.csv")

    @app.delete("/api/runs/{job_id}", status_code=204)
    def delete_run(job_id: JobId) -> None:
        find(job_id)
        try:
            jobs.delete(job_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
