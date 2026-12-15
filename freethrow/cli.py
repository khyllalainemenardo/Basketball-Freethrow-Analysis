"""Command line: analyse a clip, make a label template, compare labels, open the website."""

import argparse
from uuid import uuid4
from pathlib import Path

from freethrow.agreement import agree_files
from freethrow.compare import compare_files
from freethrow.labels import write_template
from freethrow.run import ADAPTERS, analyze_clip
from freethrow.video import frame_step, inspect
from freethrow.wrist_feasibility import run_wrist_feasibility


def analyze(args: argparse.Namespace) -> None:
    info = inspect(args.video)
    analysed_fps = info.fps / frame_step(info.fps, args.fps)
    run_id = uuid4().hex
    out = args.out / f"{args.video.stem}_{args.model}_{analysed_fps:.0f}fps_{run_id}"
    summary = analyze_clip(
        args.video, out, hand=args.hand, model=args.model, fps=args.fps,
        min_confidence=args.min_confidence, run_id=run_id,
    )  # fmt: skip

    print(f"Model:    {summary.settings['model']}")
    print(f"Video:    {info.width}x{info.height}, {info.fps:g} FPS source, {analysed_fps:g} FPS analysed")
    print(f"Frames:   {summary.frames}, {summary.ms_per_frame:.0f} ms per frame")
    print("Measured: (percent of frames that were not NA; this is NOT accuracy)")
    for metric, count in summary.measured.items():
        print(f"  {metric:<23}{100 * count / summary.frames:5.1f}%")
    print(f"Saved to: {out}")


def template(args: argparse.Namespace) -> None:
    folder = args.out / args.video.stem
    labels = write_template(args.video, args.annotator, folder, args.hand)
    print(f"Frames to look at: {folder / 'frames'}")
    print(f"File to fill in:   {labels}")


def compare(args: argparse.Namespace) -> None:
    print(compare_files(args.run, args.labels, args.reviewed_version))


def agree(args: argparse.Namespace) -> None:
    print(agree_files(args.first, args.second, args.max_pixels, args.max_degrees))


def wrist_check(args: argparse.Namespace) -> None:
    out = args.out / f"{args.video.stem}_wrist_{uuid4().hex}"
    result = run_wrist_feasibility(
        args.video, out, hand=args.hand, fps=args.fps,
        min_confidence=args.min_confidence,
    )  # fmt: skip
    print("Wrist feasibility investigation only; this is NOT an accuracy result.")
    print(f"Frames:   {result['frames']}")
    print(f"Coverage: {100 * result['coverage']:.1f}% supported")
    for status, count in result["counts"].items():
        print(f"  {status:<20}{count}")
    print(f"Saved to: {out}")


def web(args: argparse.Namespace) -> None:
    import uvicorn  # these are only needed here, and slow to load

    from freethrow.web.server import create_app

    app = create_app(args.root, args.public_host)
    if args.public_host:
        # Hosted behind an HTTPS proxy such as Railway's: trust its forwarded
        # scheme and client address, so same-site checks and secure cookies work.
        print(f"Serving https://{args.public_host} (listening on {args.host}:{args.port})")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning",
                    proxy_headers=True, forwarded_allow_ips="*")  # fmt: skip
    else:
        print(f"Open http://127.0.0.1:{args.port} in your browser. Press Ctrl+C here to stop.")
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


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
    blank.add_argument("--hand", choices=("left", "right"), help="shooting side of the labels")
    blank.add_argument("--out", type=Path, default=Path("data/labels"))
    blank.set_defaults(action=template)

    check = commands.add_parser("compare", help="compare a run with hand labels")
    check.add_argument("run", type=Path, help="a folder made by 'analyze'")
    check.add_argument("labels", type=Path, help="a filled-in label file")
    check.add_argument("--reviewed-version", help="reviewer-assigned version for this exact label file")
    check.set_defaults(action=compare)

    both = commands.add_parser("agree", help="compare two annotators' label files")
    both.add_argument("first", type=Path)
    both.add_argument("second", type=Path)
    both.add_argument("--max-pixels", type=float, help="flag joints further apart than this")
    both.add_argument("--max-degrees", type=float, help="flag angles further apart than this")
    both.set_defaults(action=agree)

    wrist = commands.add_parser(
        "wrist-check", help="investigate hand-landmark availability for wrist flexion"
    )
    wrist.add_argument("video", type=Path)
    wrist.add_argument("--hand", choices=("left", "right"), required=True)
    wrist.add_argument("--fps", type=float, help="downsample to this rate, e.g. 30")
    wrist.add_argument("--min-confidence", type=float, default=0.5)
    wrist.add_argument("--out", type=Path, default=Path("outputs"))
    wrist.set_defaults(action=wrist_check)

    site = commands.add_parser("web", help="open the website on this computer")
    site.add_argument("--port", type=int, default=8000)
    site.add_argument("--host", default="127.0.0.1",
                      help="address to listen on; only change it for a hosted deployment")  # fmt: skip
    site.add_argument("--public-host",
                      help="domain of a hosted HTTPS deployment, e.g. myapp.up.railway.app")  # fmt: skip
    site.add_argument("--root",type=Path,default=Path("data/web"))
    site.set_defaults(action=web)

    from freethrow.registry import Registry, ROLES
    from freethrow.storage import snapshot
    from getpass import getpass
    accounts=commands.add_parser("create-user",help="provision a coded workstation account")
    accounts.add_argument("code")
    accounts.add_argument("role", choices=ROLES)
    accounts.add_argument("--root",type=Path,default=Path("data/web"))
    accounts.set_defaults(action=lambda a: Registry(a.root).add_user(a.code,a.role,getpass("Password (12+ characters): ")))
    for name in ("backup","restore"):
        maintenance=commands.add_parser(name,help="copy database and artifacts to a new directory")
        maintenance.add_argument("source",type=Path)
        maintenance.add_argument("destination",type=Path)
        maintenance.set_defaults(action=lambda a, restore=name=="restore": snapshot(a.source,a.destination,restore))

    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
