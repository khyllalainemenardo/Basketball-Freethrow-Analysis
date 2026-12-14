"""Optional expert-approved reference ranges for descriptive comparison.

These ranges are an experimental change-request addition, not part of the
approved SRS baseline. They are never treated as an ideal form or used to
replace the independent 2D reference measurements.
"""

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from freethrow.labels import PHASES
from freethrow.assessment import DEFINITIONS, HEIGHT
from freethrow.provenance import result_directory, write_json

VIEWS = ("side", "oblique", "front")
COLUMNS = (
    "metric",
    "phase",
    "view",
    "min_deg",
    "max_deg",
    "source",
    "citation",
    "approval_code",
    "approved_at",
    "notes",
)
REQUIRED = (
    "metric",
    "phase",
    "view",
    "min_deg",
    "max_deg",
    "citation",
    "approval_code",
)
KEY = r"^[a-f0-9]{32}$"


@dataclass(frozen=True)
class Range:
    metric: str
    phase: str
    view: str
    minimum: float
    maximum: float
    source: str
    citation: str
    approval_code: str
    approved_at: str
    notes: str

    definition: str
    unit: str
    status: str

    def matches(self, metric, phase, view, unit):
        return (self.status == "approved" and self.definition == DEFINITIONS[self.metric]
                and (self.metric, self.phase, self.view, self.unit) == (metric, phase, view, unit))

    def record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Benchmark:
    ranges: tuple[Range, ...]
    sha256: str
    citations: tuple[str, ...]
    approval_codes: tuple[str, ...]

    def meta(self, key: str) -> dict:
        return {
            "id": key,
            "kind": "experimental-approved-ranges",
            "sha256": self.sha256,
            "ranges": len(self.ranges),
            "citations": list(self.citations),
            "approval_codes": list(self.approval_codes),
            "created": datetime.now(timezone.utc).isoformat(),
            "note": (
                "Optional experimental reference ranges. Not an approved SRS baseline "
                "and not a universal ideal form."
            ),
        }


def _number(text: str | None, where: str) -> float:
    value = (text or "").strip()
    if value.upper() in ("", "NA"):
        raise ValueError(f"{where}: a degree value is required")
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{where}: '{value}' is not a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: expected a finite number")
    return number


def _text(text: str | None) -> str:
    return (text or "").strip()


def read_benchmark(path: Path) -> Benchmark:
    return _parse(path.read_bytes())


def _parse(content: bytes) -> Benchmark:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    missing = set(REQUIRED) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Benchmark CSV is missing columns: {', '.join(sorted(missing))}")

    ranges = []
    seen = set()
    for line, row in enumerate(reader, start=2):
        if not any((row.get(column) or "").strip() for column in COLUMNS):
            continue
        where = f"line {line}"
        metric = _text(row.get("metric"))
        phase = _text(row.get("phase"))
        view = _text(row.get("view"))
        if metric not in DEFINITIONS:
            raise ValueError(f"{where}: unknown metric '{metric}'")
        if metric == HEIGHT:
            raise ValueError(f"{where}: degree ranges require an angular measure")
        status = _text(row.get("status")) or "approved"
        if status not in {"draft", "approved"}:
            raise ValueError(f"{where}: expected draft or approved status")
        if phase not in PHASES:
            raise ValueError(f"{where}: unknown phase '{phase}'")
        if view not in VIEWS:
            raise ValueError(f"{where}: view must be one of {', '.join(VIEWS)}")
        if (metric, phase, view) in seen:
            raise ValueError(f"{where}: duplicate {metric}/{phase}/{view}")
        seen.add((metric, phase, view))
        minimum = _number(row.get("min_deg"), f"{where}, min_deg")
        maximum = _number(row.get("max_deg"), f"{where}, max_deg")
        if minimum > maximum:
            raise ValueError(f"{where}: min_deg is greater than max_deg")
        citation = _text(row.get("citation"))
        approval = _text(row.get("approval_code"))
        if not citation:
            raise ValueError(f"{where}: citation is required")
        if not approval:
            raise ValueError(f"{where}: approval_code is required")
        ranges.append(
            Range(
                metric=metric,
                phase=phase,
                view=view,
                minimum=minimum,
                maximum=maximum,
                source=_text(row.get("source")),
                citation=citation,
                approval_code=approval,
                approved_at=_text(row.get("approved_at")),
                notes=_text(row.get("notes")),
                definition=_text(row.get("definition")) or DEFINITIONS[metric],
                unit=_text(row.get("unit")) or "deg",
                status=status,
            )
        )

    if not ranges:
        raise ValueError("Benchmark CSV has no ranges")
    return Benchmark(
        ranges=tuple(ranges),
        sha256=hashlib.sha256(content).hexdigest(),
        citations=tuple(sorted({r.citation for r in ranges})),
        approval_codes=tuple(sorted({r.approval_code for r in ranges})),
    )


def store(root: Path, content: bytes) -> dict:
    benchmark = _parse(content)
    with result_directory(root / "benchmarks") as (staging, destination):
        (staging / "ranges.csv").write_bytes(content)
        meta = benchmark.meta(destination.name)
        write_json(staging / "meta.json", meta)
    return meta


def load(root: Path, key: str) -> tuple[Benchmark, dict]:
    if not re.fullmatch(KEY, key):
        raise ValueError("Unknown approved-reference version")
    folder = root / "benchmarks" / key
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        content = (folder / "ranges.csv").read_bytes()
    except FileNotFoundError:
        raise ValueError("Unknown approved-reference version") from None
    benchmark = _parse(content)
    if benchmark.sha256 != meta.get("sha256"):
        raise ValueError("Approved-reference version changed on disk")
    return benchmark, meta


def list_all(root: Path) -> list[dict]:
    folder = root / "benchmarks"
    if not folder.is_dir():
        return []
    found = []
    for path in folder.glob("*/meta.json"):
        if not re.fullmatch(KEY, path.parent.name):
            continue
        try:
            found.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda meta: meta.get("created", ""), reverse=True)


def saved_path(root: Path, key: str) -> Path:
    if not re.fullmatch(KEY, key):
        raise ValueError("Unknown approved-reference version")
    path = root / "benchmarks" / key / "ranges.csv"
    if not path.is_file():
        raise ValueError("Unknown approved-reference version")
    return path


def apply(rows: list[dict], summary: list[dict], benchmark: Benchmark, settings: dict) -> None:
    """Add within/outside/NA flags without changing any existing metric."""
    view = settings.get("view")
    for row in rows:
        row["reference_min"] = row["reference_max"] = row["within_reference"] = None
        if row.get("unit") != "deg" or row.get("estimate") is None:
            continue
        matches = [
            item
            for item in benchmark.ranges
            if item.matches(row.get("measure"), row.get("phase"), view, row.get("unit"))
        ]
        if not matches:
            continue
        row["reference_min"] = min(item.minimum for item in matches)
        row["reference_max"] = max(item.maximum for item in matches)
        row["within_reference"] = any(
            item.minimum <= row["estimate"] <= item.maximum for item in matches
        )

    for item in summary:
        related = [
            row
            for row in rows
            if row.get("run_id") == item.get("run_id")
            and row.get("measure") == item.get("measure")
            and row.get("within_reference") is not None
        ]
        within = sum(row["within_reference"] for row in related)
        item["reference_n"] = len(related)
        item["within_reference_n"] = within
        item["outside_reference_n"] = len(related) - within
