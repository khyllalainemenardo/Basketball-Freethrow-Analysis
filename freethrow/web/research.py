"""Local reference collection and immutable evaluation snapshots."""

import csv
import json
import math
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from freethrow.assessment import DEFINITIONS, HEIGHT, LIMITATION, assess, extra_measures
from freethrow.pose import ANNOTATION_JOINTS
from freethrow import benchmarks
from freethrow.agreement import find_differences
from freethrow.compare import compare, coverage_counts, load_run
from freethrow.labels import PHASES, read_label_file
from freethrow.provenance import result_directory, write_json
from freethrow.video import frame_jpeg, inspect

ID = r"^[a-f0-9]{32}$"


class AgreementRequest(BaseModel):
    first: str = Field(pattern=ID)
    second: str = Field(pattern=ID)
    max_pixels: float | None = Field(None, ge=0, allow_inf_nan=False)
    max_degrees: float | None = Field(None, ge=0, allow_inf_nan=False)


class Evaluation(BaseModel):
    reference: str = Field(pattern=ID)
    participant_height_px: float | None = Field(None, gt=0, allow_inf_nan=False)
    floor_y_px: float | None = Field(None, ge=0, allow_inf_nan=False)
    additional_runs: list[str] = Field(default_factory=list, max_length=8)
    benchmark: str | None = Field(None, pattern=ID)


def csv_file(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run, reference, scale=None, floor=None):
    comparison = compare(run, reference.frames)
    for name in extra_measures({}, None, None, None):
        refs, estimates = {}, {}
        for label in reference.frames:
            view = run.settings.get("view")
            refs[label.phase] = extra_measures(label.joints, view, scale, floor)[name]
            points = run.joints.get(label.source_frame, {})
            estimates[label.phase] = extra_measures(points, view, scale, floor)[name]
        comparison.angles[name] = refs, estimates
    counts = coverage_counts(comparison)
    rows = []
    for label in reference.frames:
        for name in counts:
            unit = "deg" if name in comparison.angles else "px"
            if name in comparison.angles:
                if name == HEIGHT:
                    unit = "ratio"
                refs, estimates = comparison.angles[name]
                ref, est = refs[label.phase], estimates.get(label.phase)
                error = None if est is None or ref is None else est - ref
                eligible = ref is not None
            else:
                dist = comparison.distances[name.removesuffix("_distance")]
                ref = est = None
                eligible = label.phase in dist
                error = dist.get(label.phase)
            sampled = label.source_frame in run.measurements
            rows.append(
                dict(
                    phase=label.phase,
                    frame=label.source_frame,
                    measure=name,
                    unit=unit,
                    reference=ref,
                    estimate=est,
                    error=error,
                    status=(
                        "no reference"
                        if not eligible
                        else "skipped"
                        if not sampled
                        else "unavailable"
                        if error is None
                        else "paired"
                    ),
                )
            )
    return rows, counts


def summarize(rows, counts):
    summary = []
    for measure, count in counts.items():
        selected = [r for r in rows if r["measure"] == measure]
        errors = [r["error"] for r in selected if r["error"] is not None]
        n = len(errors)
        summary.append(
            dict(
                measure=measure,
                unit=selected[0]["unit"],
                **count,
                mae=sum(map(abs, errors)) / n if n else None,
                rmse=math.sqrt(sum(e * e for e in errors) / n) if n else None,
                bias=sum(errors) / n if n and selected[0]["unit"] != "px" else None,
            )
        )
    return summary


def comparable(first, other):
    fields = (
        "source_sha256",
        "hand",
        "view",
        "width",
        "height",
        "source_fps",
        "coordinate_system",
        "angle_unit",
        "definitions",
        "metrics",
    )
    if any(first.get(k) != other.get(k) for k in ("trial_record","first_frame","last_frame")):
        return False
    return first.get("view") in {"side", "oblique", "front"} and all(
        first.get(k) is not None and first[k] == other.get(k) for k in fields
    )


def comparison_report(runs, ref, scale=None, floor=None):
    """Each configuration has its own denominator. Errors use the shared phase/frame keys."""
    results = [evaluate(run, ref, scale, floor) for run in runs]

    def key(row):
        return row["phase"], row["frame"], row["measure"]

    valid_sets = [
        {key(row) for row in rows if row["status"] == "paired"} for rows, _ in results
    ]
    common = set.intersection(*valid_sets)
    rows_out, summary_out = [], []
    for run, (rows, counts) in zip(runs, results):
        config = {
            "model": run.settings["model"],
            "fps": run.settings["analysed_fps"],
            "run_id": run.settings["run_id"],
        }
        for row in rows:
            row.update(config, common_pair=key(row) in common)
        for summary in summarize(rows, counts):
            shared = [
                r
                for r in rows
                if r["common_pair"] and r["measure"] == summary["measure"]
            ]
            errors = [r["error"] for r in shared]
            n = len(errors)
            summary_out.append(
                summary
                | config
                | {
                    "common_n": n,
                    "common_mae": sum(map(abs, errors)) / n if n else None,
                    "common_rmse": math.sqrt(sum(e * e for e in errors) / n)
                    if n
                    else None,
                    "common_bias": sum(errors) / n
                    if n and summary["unit"] != "px"
                    else None,
                    "inference_s": run.settings.get("inference_seconds"),
                    "processing_s": run.settings.get("processing_seconds"),
                }
            )
        rows_out.extend(rows)
    return rows_out, summary_out


def register(app, root, jobs, same_site, registry):
    router = APIRouter(
        prefix="/api/research/{job_id}", dependencies=[Depends(same_site)]
    )

    def folder(job_id):
        if (
            not re.fullmatch(r"[a-f0-9]{12}", job_id)
            or not (root / job_id / "run.json").is_file()
        ):
            raise HTTPException(404, "Completed run required")
        return root / job_id

    def saved(directory, section, key, filename):
        if not re.fullmatch(ID, key):
            raise HTTPException(404, "Unknown version")
        path = directory / section / key / filename
        if not path.is_file():
            raise HTTPException(404, "Version is unavailable")
        return path

    @router.get("")
    def overview(job_id: str, request: Request):
        directory = folder(job_id)
        settings = json.loads((directory / "run.json").read_text())
        if request.state.role == "annotator":
            return dict(role="annotator", actor=request.state.actor, settings={k:settings[k] for k in
                        ("clip","hand","source_sha256","width","height","first_frame","last_frame") if k in settings},
                        references=[],reports=[],candidates=[],agreements=[],joints=ANNOTATION_JOINTS,
                        phases=PHASES,frame_count=inspect(jobs.clip(job_id)).frame_count)
        refs = [
            json.loads(p.read_text())
            for p in sorted(directory.glob("references/*/meta.json"))
            if re.fullmatch(ID, p.parent.name)
        ]
        reports = [
            p.parent.name
            for p in sorted(directory.glob("evaluations/*/report.json"))
            if re.fullmatch(ID, p.parent.name)
        ]
        candidates = []
        for path in root.glob("*/run.json"):
            if path.parent != directory:
                other = json.loads(path.read_text())
                if comparable(settings, other):
                    candidates.append(
                        {
                            "job": path.parent.name,
                            "model": other["model"],
                            "fps": other["analysed_fps"],
                        }
                    )
        agreements = [
            p.parent.name
            for p in sorted(directory.glob("agreements/*/agreement.json"))
            if re.fullmatch(ID, p.parent.name)
        ]
        return dict(
            role=request.state.role, actor=request.state.actor, candidates=candidates,
            agreements=agreements,
            settings=settings,
            references=refs,
            reports=reports,
            joints=ANNOTATION_JOINTS,
            phases=PHASES,
            frame_count=inspect(jobs.clip(job_id)).frame_count,
        )

    @router.get("/frame/{index}")
    def source_frame(job_id: str, index: int):
        settings=json.loads((folder(job_id)/"run.json").read_text())
        if index < settings.get("first_frame",0) or settings.get("last_frame") is not None and index>settings["last_frame"]:
            raise HTTPException(422,"Outside selected segment")
        if not 0 <= index < 2**31:
            raise HTTPException(422, "Invalid source frame")
        return Response(frame_jpeg(jobs.clip(job_id), index), media_type="image/jpeg")

    @router.post("/references", status_code=201)
    def store(
        job_id: str, request: Request,
        file: Annotated[UploadFile, File()],
        kind: Annotated[Literal["independent", "reviewed"], Form()],
        code: Annotated[str, Form(pattern=r"^[a-zA-Z0-9_-]{1,48}$")],
        decision: Annotated[str, Form(max_length=500)] = "",
        agreement_id: Annotated[str, Form()] = "",
    ):
        directory = folder(job_id)
        settings = json.loads((directory / "run.json").read_text())
        if request.state.role == "annotator":
            if kind != "independent":
                raise HTTPException(403,"Reviewer access required")
            code=request.state.actor
        if kind=="reviewed" and request.state.role=="reviewer":
            code=request.state.actor
            if not decision.strip() or not agreement_id:
                raise ValueError("Select an agreement and record the review decision")
        if agreement_id:
            saved(directory,"agreements",agreement_id,"agreement.json")
        content = file.file.read(262145)
        if len(content) > 262144:
            raise HTTPException(413, "Reference CSV exceeds 256 KiB")
        with result_directory(directory / "references") as (stage, dest):
            path = stage / "labels.csv"
            path.write_bytes(content)
            ref = read_label_file(path, (settings["width"], settings["height"]))
            if (
                not ref.source_sha256
                or ref.source_sha256 != settings.get("source_sha256")
                or ref.hand != settings["hand"]
            ):
                raise ValueError(
                    "Verified source checksum and matching shooting hand required"
                )
            for label in ref.frames:
                if label.clip != settings["clip"]:
                    raise ValueError("Reference clip name differs")
                end=settings.get("last_frame")
                if label.source_frame < settings.get("first_frame",0) or end is not None and label.source_frame > end:
                    raise ValueError("Reference frame outside selected segment")
                frame_jpeg(jobs.clip(job_id), label.source_frame)
            meta = dict(
                id=dest.name,
                kind=kind, actor=request.state.actor, decision=decision, agreement_id=agreement_id or None, locked=(kind=="reviewed"),
                code=code,
                sha256=ref.sha256,
                created=datetime.now(timezone.utc).isoformat(),
            )
            write_json(stage / "meta.json", meta)
        registry.artifact(job_id,dest.name,kind,request.state.actor,note=decision)
        return meta

    @router.get("/references/{key}")
    def download_ref(job_id: str, key: str):
        return FileResponse(
            saved(folder(job_id), "references", key, "labels.csv"),
            filename=f"{key}.csv",
        )

    @router.post("/agreement")
    def agreement(job_id: str, body: AgreementRequest, request:Request):
        directory = folder(job_id)
        paths = [
            saved(directory, "references", key, "labels.csv")
            for key in (body.first, body.second)
        ]
        metas = [json.loads(p.with_name("meta.json").read_text()) for p in paths]
        if (
            any(m["kind"] != "independent" for m in metas)
            or metas[0]["code"] == metas[1]["code"]
        ):
            raise ValueError(
                "Choose independent versions from two different annotator codes"
            )
        rows = [
            asdict(d)
            for d in find_differences(*paths, body.max_pixels, body.max_degrees)
        ]
        from freethrow.measurements import METRICS, measure
        from freethrow.study_metrics import agreement_statistics
        first, second = [read_label_file(path).frames for path in paths]
        paired=[(measure(a.joints), measure(b.joints)) for a in first for b in second
                if a.phase==b.phase and a.source_frame==b.source_frame]
        statistics={m:agreement_statistics([(a[m],b[m]) for a,b in paired if a[m] is not None and b[m] is not None]) for m in METRICS}
        with result_directory(directory / "agreements") as (stage, dest):
            result = dict(
                id=dest.name,
                settings=body.model_dump(),
                references=metas,
                differences=rows, statistics=statistics,
                scope="Within-clip exploratory phase targets, ICC(A,1) and mean difference B minus A ±1.96 sample SD; phases repeat within one person.",
            )
            write_json(stage / "agreement.json", result)
        registry.artifact(job_id,dest.name,"agreement",request.state.actor)
        return result

    @router.get("/agreements/{key}")
    def saved_agreement(job_id: str, key: str):
        return FileResponse(
            saved(folder(job_id), "agreements", key, "agreement.json"),
            filename=f"{key}_agreement.json",
        )

    @router.post("/evaluations")
    def evaluation(job_id: str, body: Evaluation, request:Request):
        directory = folder(job_id)
        labels = saved(directory, "references", body.reference, "labels.csv")
        meta = json.loads(labels.with_name("meta.json").read_text())
        ref = read_label_file(labels)
        if meta["kind"] != "reviewed" or meta["sha256"] != ref.sha256:
            raise ValueError("Choose an intact reviewer-declared reference version")
        run = load_run(directory)
        if (
            ref.source_sha256 != run.settings.get("source_sha256")
            or ref.hand != run.settings["hand"]
        ):
            raise ValueError("Reference source identity or shooting hand changed")
        runs = [run]
        for extra in body.additional_runs:
            candidate = load_run(folder(extra))
            if not comparable(run.settings, candidate.settings):
                raise ValueError(
                    "Select runs from the same verified source, known view, hand and measurement convention"
                )
            if any(
                existing.settings["run_id"] == candidate.settings["run_id"]
                for existing in runs
            ):
                raise ValueError("Duplicate run")
            for frame in run.times_ms.keys() & candidate.times_ms.keys():
                if abs(run.times_ms[frame] - candidate.times_ms[frame]) > 0.01:
                    raise ValueError("Incompatible original frame timestamps")
            runs.append(candidate)
        scale = body.participant_height_px
        if scale and scale > run.settings["height"]:
            raise ValueError("Participant image height exceeds source image height")
        floor = body.floor_y_px
        if floor is not None and floor > run.settings["height"]:
            raise ValueError("Floor line is below the bottom of the source image")
        rows, summary = comparison_report(runs, ref, scale, floor)
        for row in rows:
            row["normalized_pixel_error"] = row["error"]/scale if scale and row["unit"]=="px" and row["error"] is not None else None
        for item in summary:
            item["mean_normalized_pixel_error"] = (item["mae"]/scale if scale and item["unit"]=="px" and item["mae"] is not None else None)
        catalog, benchmark_meta = (), None
        if body.benchmark:
            benchmark, benchmark_meta = benchmarks.load(root, body.benchmark)
            catalog = benchmark.ranges
            benchmarks.apply(rows, summary, benchmark, run.settings)
        observations, timing = [], []
        for candidate in runs:
            phase_rows, event = assess(candidate, ref, scale, catalog, floor)
            observations.extend(phase_rows)
            timing.append(event | {"run_id": candidate.settings["run_id"]})
        with result_directory(directory / "evaluations") as (stage, dest):
            result = dict(
                id=dest.name,
                reference=meta,
                settings=run.settings,
                runs=[r.settings for r in runs],
                assessment=dict(version=2, definitions=DEFINITIONS, participant_height_px=scale, floor_y_px=floor,
                                catalog=[e.record() for e in catalog], observations=observations,
                                timing=timing, limitation=LIMITATION,
                                release_rule="Unique three consecutive sampled frames: rising wrist above shoulder, elbow >=150 degrees, gain >=5 degrees then decrease."),
                rows=rows,
                summary=summary,
                benchmark=benchmark_meta,
                benchmark_note=(
                    "Optional experimental approved-reference comparison. "
                    "Not an approved SRS baseline and not a universal ideal form."
                ),
                recommendation="Insufficient reviewed study evidence and approved selection criteria for a model recommendation.",
                limitation="Single-clip projected measurements. No population accuracy conclusion.",
            )
            csv_file(stage / "assessment.csv", observations)
            csv_file(stage / "timing.csv", timing)
            csv_file(stage / "pairs.csv", rows)
            csv_file(stage / "summary.csv", summary)
            write_json(stage / "report.json", result)
        registry.artifact(job_id,dest.name,"evaluation_report",request.state.actor,body.reference)
        return result

    @router.get("/evaluations/{key}/{artifact}")
    def artifact(
        job_id: str,
        key: str,
        artifact: Literal["pairs.csv", "summary.csv", "report.json", "assessment.csv", "timing.csv"],
    ):
        return FileResponse(
            saved(folder(job_id), "evaluations", key, artifact),
            filename=f"{key}_{artifact}",
        )

    @router.get("/coach-report")
    def coach_report(job_id: str, evaluation: str, request: Request):
        directory = folder(job_id)
        report = json.loads(
            saved(directory, "evaluations", evaluation, "report.json").read_text()
        )
        primary = report["runs"][0]["run_id"]
        rows = [
            row
            for row in report.get("rows", [])
            if row.get("run_id") == primary and row.get("unit") == "deg"
        ]
        settings = report["settings"]
        return {
            "can_view_video":request.state.role=="researcher",
            "experimental": True,
            "evaluation": evaluation,
            "clip": settings.get("clip"),
            "model": settings.get("model"),
            "view": settings.get("view"),
            "hand": settings.get("hand"),
            "analysed_fps": settings.get("analysed_fps"),
            "benchmark": report.get("benchmark"),
            "benchmark_note": report.get("benchmark_note"),
            "disclaimer": (
                "Descriptive projected 2D measurements only. Not a diagnosis, "
                "coaching certification, or promise of improved shooting."
            ),
            "limitations": [
                "Single-camera projected 2D measurements; not true 3D joint angles.",
                "NA means the model could not measure that phase or joint reliably.",
                "Approved reference ranges are optional, experimental, and may not apply to this player or view.",
            ],
            "assessment": report.get("assessment"),
            "measurements": [
                {
                    key: row.get(key)
                    for key in (
                        "phase",
                        "measure",
                        "unit",
                        "estimate",
                        "error",
                        "status",
                        "reference_min",
                        "reference_max",
                        "within_reference",
                    )
                }
                for row in rows
            ],
        }

    app.include_router(router)
