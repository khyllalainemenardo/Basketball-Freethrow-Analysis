"""Descriptive image-plane measurements and experimental event timing."""
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from freethrow.labels import PHASES
from freethrow.measurements import METRICS, internal_angle

WRIST = "projected_wrist_bend"
HEIGHT = "normalized_elbow_height"
DEFINITIONS = dict(zip(METRICS, (
    "180 minus hip-knee-ankle internal angle", "180 minus shoulder-hip-knee internal angle",
    "shoulder-elbow-wrist internal angle", "hip-shoulder-elbow internal angle",
    "elbow-to-wrist angle from image up",
)))
DEFINITIONS.update({
    WRIST: "180 minus elbow-wrist-index internal angle, unsigned, side view",
    HEIGHT: "elbow y from image top divided by fixed participant image height in pixels",
})
LIMITATION = ("Projected single-camera estimates depend on view and visibility. Wrist bend cannot "
              "distinguish flexion from extension. The experimental release rule does not detect ball contact.")


class LiteratureRange(BaseModel):
    """Operator-maintained catalog, loaded only from the workstation filesystem."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    source: str = Field(min_length=1)
    measurement: str
    definition: str = Field(min_length=1)
    phase: str
    unit: Literal["deg", "ratio"]
    view: Literal["side", "front", "oblique"]
    low: float
    high: float
    status: Literal["draft", "approved"]
    reviewer_code: str = Field(min_length=1)
    limitations: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_range(self):
        if self.low > self.high or self.phase not in PHASES or self.measurement not in DEFINITIONS:
            raise ValueError("Check literature range, phase and measurement")
        return self


def extra_measures(joints, view, scale):
    bend = None
    if view == "side" and {"elbow", "wrist", "index"} <= joints.keys():
        angle = internal_angle(joints["elbow"], joints["wrist"], joints["index"])
        if angle is not None:
            bend = 180 - angle
    elbow = joints.get("elbow")
    height = elbow.y / scale if elbow and scale and math.isfinite(scale) and scale > 0 else None
    return {WRIST: bend, HEIGHT: height}


def release_event(run):
    """Unique local extension maximum after arm elevation; ambiguous candidates return NA."""
    step = run.settings["frame_step"]
    candidates = []
    for frame, points in run.joints.items():
        before, after = frame - step, frame + step
        previous = run.joints.get(before, {})
        if not ({"wrist", "shoulder"} <= points.keys() and "wrist" in previous):
            continue
        angles = [run.measurements.get(i, {}).get("elbow_angle") for i in (before, frame, after)]
        if any(a is None for a in angles):
            continue
        a, b, c = angles
        if (points["wrist"].y < points["shoulder"].y and points["wrist"].y < previous["wrist"].y
                and b >= 150 and b - a >= 5 and b > c):
            candidates.append(frame)
    return candidates[0] if len(candidates) == 1 else None


def assess(run, reference, scale, catalog):
    view = run.settings.get("view")
    manual = next((r.source_frame for r in reference.frames if r.phase == "release"), None)
    event = release_event(run)
    delta = None if event is None or manual is None else event - manual
    timing = dict(model=run.settings["model"], estimated_frame=event, reviewed_frame=manual,
                  signed_frames=delta, absolute_frames=None if delta is None else abs(delta),
                  signed_ms=None if delta is None else 1000 * delta / run.settings["source_fps"],
                  absolute_ms=None if delta is None else 1000 * abs(delta) / run.settings["source_fps"],
                  analysed_intervals=None if delta is None else abs(delta) / run.settings["frame_step"],
                  status="unique pose candidate" if event is not None else "no unique eligible extension peak")
    observations = []
    for phase, frame in [(r.phase, r.source_frame) for r in reference.frames] + (
            [("estimated_release", event)] if event is not None else []):
        values = run.measurements.get(frame, {}) | extra_measures(run.joints.get(frame, {}), view, scale)
        for metric, definition in DEFINITIONS.items():
            value = values.get(metric)
            unit = "ratio" if metric == HEIGHT else "deg"
            compatible = [entry for entry in catalog if entry.status == "approved"
                          and (entry.measurement, entry.definition, entry.phase, entry.unit, entry.view)
                          == (metric, definition, phase, unit, view)]
            for entry in compatible or [None]:
                context = "no compatible approved range"
                if entry and value is not None:
                    context = "below range" if value < entry.low else "above range" if value > entry.high else "within range"
                elif value is None:
                    context = "estimate unavailable"
                observations.append(dict(model=run.settings["model"], run_id=run.settings["run_id"],
                                         phase=phase, frame=frame, measure=metric, estimate=value,
                                         unit=unit, context=context, source=entry.source if entry else None,
                                         low=entry.low if entry else None, high=entry.high if entry else None,
                                         limitations=entry.limitations if entry else None))
    return observations, timing
