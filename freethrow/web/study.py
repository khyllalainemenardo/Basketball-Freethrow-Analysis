"""Workstation accounts, scoped access and trial registration."""

import json
import re
import sqlite3
from datetime import date
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from freethrow.registry import CODE, token_hash

Code = Annotated[str, Field(pattern="^" + CODE + "$")]
JOB = r"[0-9a-f]{12}"


class Login(BaseModel):
    code: Code
    password: str = Field(max_length=256)


class Protocol(BaseModel):
    study: Code
    description: str = Field(min_length=1, max_length=1000)
    views: list[Literal["side", "front", "oblique", "unspecified"]] = Field(
        min_length=1
    )
    fps: list[Literal["native", "30"]] = Field(min_length=1)
    thresholds: dict[
        Literal["mediapipe", "movenet"],
        Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)],
    ] = Field(min_length=1)
    locked: bool = False


class Participant(BaseModel):
    code: Code
    hand: Literal["left", "right"]
    cohort: Literal["pilot", "held-out"]
    consent_date: date


class Trial(BaseModel):
    code: Code
    participant: Code
    protocol: int
    outcome: Literal["made", "missed", "unknown"]
    coach: Code | None = None


def register(app: FastAPI, registry, jobs):
    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, error):
        return JSONResponse(
            {"detail": "Duplicate identifier or missing related record"},
            status_code=409,
        )

    @app.middleware("http")
    async def access(request, call_next):
        path, method = request.url.path, request.method
        if not path.startswith("/api/"):
            return await call_next(request)
        origin = request.headers.get("origin")
        if (
            method not in ("GET", "HEAD")
            and origin
            and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            return JSONResponse({"detail": "Cross-origin change rejected"}, 403)
        if path == "/api/login" and method == "POST":
            return await call_next(request)
        user = registry.identity(request.cookies.get("session", ""))
        if path == "/api/session" and method == "GET":
            return JSONResponse(
                dict(user=dict(user) if user else None),
                headers={"Cache-Control": "no-store"},
            )
        if not user:
            return JSONResponse({"detail": "Sign in on the workstation"}, 401)
        actor, role = user
        request.state.actor, request.state.role = actor, role
        allowed = role == "researcher" or path in (
            "/api/me",
            "/api/logout",
            "/api/tasks",
        )
        match = re.fullmatch(r"/api/(runs|research)/(" + JOB + r")(.*)", path)
        if match:
            area, job, tail = match.groups()
            trial = registry.access(job)
            if (
                trial
                and trial["consent"] != "active"
                and not (
                    role == "researcher"
                    and method == "DELETE"
                    and area == "runs"
                    and not tail
                )
            ):
                return JSONResponse({"detail": "Consent withdrawn"}, 403)
            if trial and area == "research":
                if role == "annotator":
                    allowed = (
                        method == "GET"
                        and (not tail or re.fullmatch(r"/frame/\d+", tail))
                    ) or (method == "POST" and tail == "/references")
                if role == "reviewer":
                    allowed = (
                        method == "GET"
                        and (
                            not tail
                            or re.fullmatch(
                                r"/(?:frame/\d+|references/[a-f0-9]{32}|agreements/[a-f0-9]{32})",
                                tail,
                            )
                        )
                    ) or (method == "POST" and tail in ("/agreement", "/references"))
                if role == "coach":
                    allowed = (
                        method == "GET"
                        and tail == "/coach-report"
                        and trial["coach"] == actor
                    )
        if role == "reviewer" and path == "/api/benchmarks" and method == "GET":
            allowed = True
        if not allowed:
            return JSONResponse(
                {"detail": "Access is restricted for this account"}, 403
            )
        response = await call_next(request)
        if response.status_code < 400 and (
            method not in ("GET", "HEAD")
            or path.endswith((".csv", ".json", "/coach-report", "/summary"))
        ):
            with registry.connection(True) as db:
                registry.audit(db, actor, method, path)
        return response

    @app.post("/api/login")
    def login(body: Login, request: Request):
        token = registry.login(body.code, body.password)
        if not token:
            raise HTTPException(401, "Invalid login")
        res = JSONResponse({"signed_in": True})
        # Over HTTPS (a hosted deployment), never let the browser send it over plain HTTP.
        res.set_cookie(
            "session", token, httponly=True, samesite="strict", max_age=28800, path="/",
            secure=request.url.scheme == "https",
        )
        return res

    @app.post("/api/logout")
    def logout(request: Request):
        with registry.connection(True) as db:
            db.execute(
                "DELETE FROM sessions WHERE token=?",
                (token_hash(request.cookies["session"]),),
            )
        res = JSONResponse({"signed_in": False})
        res.delete_cookie("session")
        return res

    @app.get("/api/me")
    def me(request: Request):
        return dict(code=request.state.actor, role=request.state.role)

    @app.post("/api/protocols", status_code=201)
    def protocol(body: Protocol, request: Request):
        with registry.connection(True) as db:
            db.execute("INSERT OR IGNORE INTO studies VALUES(?)", (body.study,))
            version = db.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM protocols WHERE study=?",
                (body.study,),
            ).fetchone()[0]
            from freethrow.run import ADAPTERS

            rules = body.model_dump(exclude={"locked", "study"})
            rules["model_versions"] = {m: ADAPTERS[m].name for m in body.thresholds}
            pk = db.execute(
                "INSERT INTO protocols(study,version,rules,locked) VALUES(?,?,?,?)",
                (body.study, version, json.dumps(rules), body.locked),
            ).lastrowid
            registry.audit(db, request.state.actor, "protocol version", str(pk))
        return dict(id=pk, version=version)

    @app.post("/api/protocols/{key}/lock")
    def lock(key: int):
        with registry.connection(True) as db:
            if not db.execute(
                "UPDATE protocols SET locked=1 WHERE id=?", (key,)
            ).rowcount:
                raise HTTPException(404, "Unknown configuration")
        return {"locked": True}

    @app.post("/api/participants", status_code=201)
    def participant(body: Participant, request: Request):
        if body.consent_date > date.today():
            raise ValueError("Consent date is in the future")
        with registry.connection(True) as db:
            db.execute(
                "INSERT INTO participants VALUES(?,?,?)",
                (body.code, body.hand, body.cohort),
            )
            db.execute(
                "INSERT INTO consents(participant,status,recorded,actor) VALUES(?,'active',?,?)",
                (body.code, body.consent_date.isoformat(), request.state.actor),
            )
        return {"code": body.code}

    @app.post("/api/participants/{code}/withdraw")
    def withdraw(code: str, request: Request):
        with registry.connection(True) as db:
            if not db.execute(
                "SELECT 1 FROM participants WHERE code=?", (code,)
            ).fetchone():
                raise HTTPException(404, "Unknown participant")
            db.execute(
                "INSERT INTO consents(participant,status,recorded,actor) VALUES(?,'withdrawn',CURRENT_TIMESTAMP,?)",
                (code, request.state.actor),
            )
            ids = [
                r[0]
                for r in db.execute(
                    "SELECT runs.id FROM runs JOIN videos ON video=videos.id JOIN trials ON trial=trials.code WHERE participant=?",
                    (code,),
                )
            ]
            jobs.withdraw(ids)
        return {"status": "withdrawn"}

    @app.post("/api/trials", status_code=201)
    def trial(body: Trial):
        with registry.connection(True) as db:
            if not db.execute(
                "SELECT 1 FROM protocols WHERE id=? AND locked=1", (body.protocol,)
            ).fetchone():
                raise ValueError("Lock the protocol version before registering a trial")
            row = db.execute(
                "SELECT status FROM consents WHERE participant=? ORDER BY id DESC LIMIT 1",
                (body.participant,),
            ).fetchone()
            if not row or row[0] != "active":
                raise ValueError("Active recorded consent required")
            if (
                body.coach
                and not db.execute(
                    "SELECT 1 FROM users WHERE role='coach' AND code=?", (body.coach,)
                ).fetchone()
            ):
                raise ValueError("Unknown coach account")
            db.execute(
                "INSERT INTO trials VALUES(?,?,?,?,?)",
                (body.code, body.participant, body.protocol, body.outcome, body.coach),
            )
        return {"code": body.code}

    @app.get("/api/registry")
    def overview():
        with registry.connection() as db:
            records = {
                name: [
                    dict(r)
                    for r in db.execute("SELECT * FROM " + name + " ORDER BY rowid")
                ]
                for name in ("protocols", "participants", "consents", "trials")
            }
            records["withdrawn_runs"] = [
                dict(r)
                for r in db.execute("""SELECT runs.id,trial,participant FROM runs
                JOIN videos ON video=videos.id JOIN trials ON trial=trials.code WHERE
                (SELECT status FROM consents WHERE participant=trials.participant ORDER BY id DESC LIMIT 1)='withdrawn'""")
                if (jobs.root / r["id"] / "job.json").is_file()
            ]
            return records

    @app.get("/api/tasks")
    def tasks(request: Request):
        with registry.connection() as db:
            rows = db.execute("""SELECT runs.id AS job,trial,coach FROM runs JOIN videos ON video=videos.id
                  JOIN trials ON videos.trial=trials.code WHERE (SELECT status FROM consents WHERE
                  participant=trials.participant ORDER BY id DESC LIMIT 1)='active'""").fetchall()
            result = []
            for row in rows:
                job = row["job"]
                if not (jobs.root / job / "run.json").exists():
                    continue
                if request.state.role == "coach":
                    if row["coach"] == request.state.actor:
                        result.extend(
                            dict(
                                label=row["trial"] + " · " + p.parent.name[:8],
                                url=f"/coach.html?run={job}&evaluation={p.parent.name}",
                            )
                            for p in (jobs.root / job).glob("evaluations/*/report.json")
                        )
                else:
                    result.append(
                        dict(
                            label=row["trial"] + " · " + job,
                            url="/research.html?run=" + job,
                        )
                    )
            return result
