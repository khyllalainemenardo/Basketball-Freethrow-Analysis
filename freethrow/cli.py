"""Command line: analyse a clip, make a label template, compare the two."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from freethrow.adapters import PoseAdapter
from freethrow.adapters.mediapipe_pose import MediaPipePose
from freethrow.agreement import agree_files
from freethrow.compare import compare_files
from freethrow.labels import write_template
from freethrow.measurements import METRICS, measure
from freethrow.pose import FramePose, Keypoint
from freethrow.video import frame_step, inspect, read_frames

ADAPTERS: dict[str, type[PoseAdapter]] = {"mediapipe": MediaPipePose}

BONES = (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
    ("hip", "knee"), ("knee", "ankle"),
)  # fmt: skip


def draw(image: np.ndarray, joints: dict[str, Keypoint], values: dict[str, float | None]) -> None:
    for a, b in BONES:
        if a in joints and b in joints:
            start, end = ((round(joints[j].x), round(joints[j].y)) for j in (a, b))
            cv2.line(image, start, end, (0, 200, 255), 2, cv2.LINE_AA)
    for point in joints.values():
        cv2.circle(image, (round(point.x), round(point.y)), 4, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (330, 24 + 22 * len(values)), (0, 0, 0), -1)
    for row, (metric, value) in enumerate(values.items()):
        text = f"{metric}: {'NA' if value is None else f'{value:.0f} deg'}"
        cv2.putText(image, text, (10, 24 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip


def analyze(args: argparse.Namespace) -> None:
    info = inspect(args.video)
    step = frame_step(info.fps, args.fps)
    analysed_fps = info.fps / step
    out = args.out / f"{args.video.stem}_{args.model}_{analysed_fps:.0f}fps"
    out.mkdir(parents=True, exist_ok=True)
    # Remove results of an earlier run, so old numbers cannot be mistaken for new ones.
    for old in (out / "run.json", *out.glob("comparison_*.csv")):
        old.unlink(missing_ok=True)

    adapter = ADAPTERS[args.model]()
    writer = cv2.VideoWriter(
        str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), analysed_fps,
        (info.width, info.height),
    )  # fmt: skip
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the overlay video")

    frames = 0
    inference_seconds = 0.0
    measured = dict.fromkeys(METRICS, 0)
    try:
        with (
            open(out / "keypoints.csv", "w", newline="") as kp_file,
            open(out / "measurements.csv", "w", newline="") as ms_file,
        ):
            keypoint_rows, measurement_rows = csv.writer(kp_file), csv.writer(ms_file)
            keypoint_rows.writerow(["source_frame", "time_ms", "joint", "x_px", "y_px", "confidence"])
            measurement_rows.writerow(["source_frame", "time_ms", *METRICS])

            for source_frame, time_ms, image in read_frames(args.video, step):
                started = time.perf_counter()
                pose = FramePose(source_frame, time_ms, adapter.infer(image, time_ms))
                inference_seconds += time.perf_counter() - started

                joints = pose.shooting_side(args.hand, args.min_confidence)
                values = measure(joints)
                frames += 1
                for metric, value in values.items():
                    measured[metric] += value is not None

                stamp = [source_frame, f"{time_ms:.2f}"]
                # Raw output keeps every joint, including low-confidence ones (FR-11).
                for joint, p in pose.keypoints.items():
                    keypoint_rows.writerow(
                        [*stamp, joint, f"{p.x:.2f}", f"{p.y:.2f}", f"{p.confidence:.4f}"]
                    )
                measurement_rows.writerow(
                    [*stamp, *("NA" if v is None else f"{v:.2f}" for v in values.values())]
                )
                draw(image, joints, values)
                writer.write(image)
    finally:
        writer.release()
        adapter.close()

    # Written last, so a run that failed halfway has no run.json (NFR-R02).
    settings = {
        "clip": args.video.name,
        "model": adapter.name,
        "hand": args.hand,
        "min_confidence": args.min_confidence,
        "source_fps": info.fps,
        "frame_step": step,
        "width": info.width,
        "height": info.height,
    }
    (out / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    print(f"Model:    {adapter.name}")
    print(f"Video:    {info.width}x{info.height}, {info.fps:g} FPS source, {analysed_fps:g} FPS analysed")
    print(f"Frames:   {frames}, {1000 * inference_seconds / frames:.0f} ms per frame")
    print("Measured: (percent of frames that were not NA; this is NOT accuracy)")
    for metric, count in measured.items():
        print(f"  {metric:<23}{100 * count / frames:5.1f}%")
    print(f"Saved to: {out}")


def template(args: argparse.Namespace) -> None:
    folder = args.out / args.video.stem
    labels = write_template(args.video, args.annotator, folder)
    print(f"Frames to look at: {folder / 'frames'}")
    print(f"File to fill in:   {labels}")


def compare(args: argparse.Namespace) -> None:
    print(compare_files(args.run, args.labels))


def agree(args: argparse.Namespace) -> None:
    print(agree_files(args.first, args.second, args.max_pixels, args.max_degrees))


def main() -> None:
    parser = argparse.ArgumentParser(prog="freethrow", description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("analyze", help="run a pose model on one clip")
    run.add_argument("video", type=Path)
    run.add_argument("--hand", choices=("left", "right"), required=True, help="shooting hand")
    run.add_argument("--model", choices=sorted(ADAPTERS), default="mediapipe")
    run.add_argument("--fps", type=float, help="downsample to this rate, e.g. 30")
    run.add_argument("--min-confidence", type=float, default=0.5,
                     help="placeholder default; fix it during the pilot")  # fmt: skip
    run.add_argument("--out", type=Path, default=Path("outputs"))
    run.set_defaults(action=analyze)

    blank = commands.add_parser("template", help="export frames and an empty label file")
    blank.add_argument("video", type=Path)
    blank.add_argument("--annotator", required=True, help="coded name, e.g. A or B")
    blank.add_argument("--out", type=Path, default=Path("data/labels"))
    blank.set_defaults(action=template)

    check = commands.add_parser("compare", help="compare a run with hand labels")
    check.add_argument("run", type=Path, help="a folder made by 'analyze'")
    check.add_argument("labels", type=Path, help="a filled-in label file")
    check.set_defaults(action=compare)

    both = commands.add_parser("agree", help="compare two annotators' label files")
    both.add_argument("first", type=Path)
    both.add_argument("second", type=Path)
    both.add_argument("--max-pixels", type=float, help="flag joints further apart than this")
    both.add_argument("--max-degrees", type=float, help="flag angles further apart than this")
    both.set_defaults(action=agree)

    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
