"""Descriptive image-plane measurements and experimental event timing."""

import math


from freethrow.measurements import internal_angle

WRIST = "projected_wrist_bend"
HEIGHT = "normalized_elbow_height"
DEFINITIONS = {
    "knee_flexion": "180 minus hip-knee-ankle internal angle",
    "hip_flexion": "180 minus shoulder-hip-knee internal angle",
    "elbow_angle": "shoulder-elbow-wrist internal angle",
    "shoulder_angle": "hip-shoulder-elbow internal angle",
    "forearm_from_vertical": "elbow-to-wrist angle from image up",
    WRIST: "180 minus elbow-wrist-index internal angle, unsigned, side view",
    HEIGHT: "image floor line y minus elbow y, divided by fixed participant standing height in image pixels",
}
LIMITATION = (
    "Projected single-camera estimates depend on view and visibility. Wrist bend cannot "
    "distinguish flexion from extension. The experimental release rule does not detect ball contact."
)


def _positive(value):
    return value is not None and math.isfinite(value) and value > 0


def extra_measures(joints, view, scale, floor=None):
    """Wrist bend (side view) and elbow height above the calibrated floor line.

    Elbow height follows SRS NFR-R04: the elbow's height above the image floor line,
    as a share of the participant's standing height in the image. 1.0 means level
    with the top of the head. Without a floor line or height it is NA.
    """
    bend = None
    if view == "side" and {"elbow", "wrist", "index"} <= joints.keys():
        angle = internal_angle(joints["elbow"], joints["wrist"], joints["index"])
        if angle is not None:
            bend = 180 - angle
    elbow = joints.get("elbow")
    height = (
        (floor - elbow.y) / scale
        if elbow and _positive(scale) and floor is not None and math.isfinite(floor)
        else None
    )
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
        angles = [
            run.measurements.get(i, {}).get("elbow_angle")
            for i in (before, frame, after)
        ]
        if any(a is None for a in angles):
            continue
        a, b, c = angles
        if (
            points["wrist"].y < points["shoulder"].y
            and points["wrist"].y < previous["wrist"].y
            and b >= 150
            and b - a >= 5
            and b > c
        ):
            candidates.append(frame)
    return candidates[0] if len(candidates) == 1 else None


def assess(run, reference, scale, catalog, floor=None):
    view = run.settings.get("view")
    manual = next(
        (r.source_frame for r in reference.frames if r.phase == "release"), None
    )
    event = release_event(run)
    delta = None if event is None or manual is None else event - manual
    timing = dict(
        model=run.settings["model"],
        estimated_frame=event,
        reviewed_frame=manual,
        signed_frames=delta,
        absolute_frames=None if delta is None else abs(delta),
        signed_ms=None if delta is None else 1000 * delta / run.settings["source_fps"],
        absolute_ms=None
        if delta is None
        else 1000 * abs(delta) / run.settings["source_fps"],
        analysed_intervals=None
        if delta is None
        else abs(delta) / run.settings["frame_step"],
        status="unique pose candidate"
        if event is not None
        else "no unique eligible extension peak",
    )
    observations = []
    for phase, frame in [(r.phase, r.source_frame) for r in reference.frames] + (
        [("estimated_release", event)] if event is not None else []
    ):
        values = run.measurements.get(frame, {}) | extra_measures(
            run.joints.get(frame, {}), view, scale, floor
        )
        for metric in DEFINITIONS:
            value = values.get(metric)
            unit = "ratio" if metric == HEIGHT else "deg"
            compatible = [
                entry for entry in catalog if entry.matches(metric, phase, view, unit)
            ]
            for entry in compatible or [None]:
                context = "no compatible approved range"
                if entry and value is not None:
                    context = (
                        "below range"
                        if value < entry.minimum
                        else "above range"
                        if value > entry.maximum
                        else "within range"
                    )
                elif value is None:
                    context = "estimate unavailable"
                observations.append(
                    dict(
                        model=run.settings["model"],
                        run_id=run.settings["run_id"],
                        phase=phase,
                        frame=frame,
                        measure=metric,
                        estimate=value,
                        unit=unit,
                        context=context,
                        source=entry.citation if entry else None,
                        low=entry.minimum if entry else None,
                        high=entry.maximum if entry else None,
                        limitations=entry.notes if entry else None,
                    )
                )
    return observations, timing
