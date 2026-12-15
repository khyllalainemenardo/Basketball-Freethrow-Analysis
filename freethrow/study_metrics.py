"""Descriptive, participant-balanced study summaries."""

from collections import defaultdict
import json
from statistics import mean, stdev


def agreement_statistics(pairs):
    """Two-way absolute agreement single measure ICC(A,1), two raters, complete targets."""
    n = len(pairs)
    result = dict(n=n, icc_a1=None, bias=None, lower_loa=None, upper_loa=None)
    if n < 2:
        return result
    means = [mean(pair) for pair in pairs]
    grand = mean(means)
    raters = list(map(mean, zip(*pairs)))
    targets_ms = 2 * sum((m - grand) ** 2 for m in means) / (n - 1)
    raters_ms = n * sum((m - grand) ** 2 for m in raters)
    residual_ms = sum(
        (x - means[i] - raters[j] + grand) ** 2
        for i, p in enumerate(pairs)
        for j, x in enumerate(p)
    ) / (n - 1)
    denominator = targets_ms + residual_ms + 2 * (raters_ms - residual_ms) / n
    diff = [b - a for a, b in pairs]
    bias, sd = mean(diff), stdev(diff)
    return dict(
        n=n,
        icc_a1=(targets_ms - residual_ms) / denominator if denominator > 0 else None,
        bias=bias,
        lower_loa=bias - 1.96 * sd,
        upper_loa=bias + 1.96 * sd,
    )


def study_summary(root, registry, study=None, cohort=None):
    """Latest evaluation per source/configuration. Keep protocols, phases and cohorts separate."""
    with registry.connection() as db:
        artifacts = db.execute("""SELECT a.run,a.id FROM artifacts a WHERE kind='evaluation_report'
                                 ORDER BY a.rowid""").fetchall()
    latest = {}
    for job, key in artifacts:
        trial = registry.access(job)
        if (
            not trial
            or trial["consent"] != "active"
            or (study and trial["study"] != study)
            or (cohort and trial["cohort"] != cohort)
        ):
            continue
        path = root / job / "evaluations" / key / "report.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        for run in report["runs"]:
            condition = (
                trial["study"],
                trial["protocol"],
                trial["cohort"],
                run["view"],
                run["model"],
                run["model_details"].get("checkpoint_sha256"),
                run["analysed_fps"],
                run["min_confidence"],
            )
            ident = (
                condition,
                trial["participant"],
                trial["code"],
                run["source_sha256"],
                run.get("first_frame", 0),
                run.get("last_frame"),
            )
            latest[ident] = (
                run,
                [row for row in report["rows"] if row["run_id"] == run["run_id"]],
            )
    groups = defaultdict(list)
    for (condition, person, *_), (run, rows) in latest.items():
        for r in rows:
            groups[(*condition, r["measure"], r["phase"], r["unit"])].append(
                (person, r, run)
            )
    columns = (
        "study",
        "protocol",
        "cohort",
        "view",
        "model",
        "checkpoint",
        "fps",
        "cutoff",
        "measure",
        "phase",
        "unit",
    )
    result = []
    for group, observations in groups.items():
        people = defaultdict(list)
        eligible = measured = 0
        timings = {}
        for person, row, run in observations:
            eligible += row["status"] != "no reference"
            if row["status"] == "paired":
                measured += 1
                people[person].append(row["error"])
            timings[run["run_id"]] = run.get("processing_seconds")
        result.append(
            dict(zip(columns, group))
            | dict(
                participants=len({p for p, _, _ in observations}),
                participants_measured=len(people),
                eligible=eligible,
                measured=measured,
                coverage_percent=100 * measured / eligible if eligible else None,
                participant_mean_mae=mean(
                    mean(map(abs, errors)) for errors in people.values()
                )
                if people
                else None,
                runs=len(timings),
                mean_processing_s=mean(v for v in timings.values() if v is not None)
                if any(v is not None for v in timings.values())
                else None,
            )
        )
    return result
