"""CLI entry for Judge.

Usage:
    python -m judge                 # launch GUI
    python -m judge gui
    python -m judge analyze PATH... [--output reports/out] [--format all]
    python -m judge demo [--duration 20]
    python -m judge evidence-pack REPORT.json [-o pack.zip] [--lat LAT] [--lon LON]
    python -m judge version
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_gui(_args: argparse.Namespace) -> int:
    from judge.gui.main import main as gui_main
    gui_main()
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    from judge import __version__
    print(f"judge {__version__}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from judge.utils.demo import generate_demo_dataset
    from judge.core.session import AnalysisSession
    from judge.reporting.generator import generate_report

    out_dir = Path(args.output_dir)
    print(f"Generating synthetic demo dataset ({args.duration:.0f}s)...")
    files = generate_demo_dataset(out_dir, duration_s=args.duration)
    print("Dataset:", files)

    session = AnalysisSession(
        sensitivity=args.sensitivity,
        min_event_duration=args.min_duration,
        cross_modal_window=args.window,
    )
    session.add_file(files["video"])
    session.add_file(files["audio"])
    session.add_file(files["sensor"])

    print("Running detectors + fusion...")
    result = session.run()
    print(f"Detected {len(result.events)} candidate events.")
    for ev in sorted(result.events, key=lambda e: -e.score)[:8]:
        print(f"  [{ev.modality.value}] {ev.pretty_time()} score={ev.score:.2f}  {ev.description[:72]}")

    report_dir = Path(args.report)
    report_dir.parent.mkdir(parents=True, exist_ok=True)
    report = generate_report(result, report_dir, format=args.format)
    print(f"Report: {report}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from judge.core.session import AnalysisSession
    from judge.reporting.generator import generate_report

    session = AnalysisSession(
        sensitivity=args.sensitivity,
        min_event_duration=args.min_duration,
        cross_modal_window=args.window,
    )
    added = 0
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            added += session.add_directory(path, recursive=not args.no_recursive)
        else:
            if session.add_file(path):
                added += 1
    if added == 0:
        print("No supported files were added.", file=sys.stderr)
        return 1

    print(f"Analyzing {len(session.files)} file(s)...")
    result = session.run()
    print(f"Detected {len(result.events)} candidate events.")
    for ev in sorted(result.events, key=lambda e: -e.score)[: args.top]:
        print(f"  [{ev.modality.value}] {ev.pretty_time()} score={ev.score:.2f}  {ev.description[:72]}")

    if args.output:
        out = generate_report(result, Path(args.output), format=args.format)
        print(f"Report: {out}")
    return 0



def _cmd_evidence_pack(args: argparse.Namespace) -> int:
    import json

    from judge.core.models import AnalysisResult
    from judge.reporting.evidence_pack import (
        SiteCoordinateError,
        export_evidence_pack,
        resolve_site_coordinates,
    )

    report_path = Path(args.report)
    if not report_path.is_file():
        print(f"Report not found: {report_path}", file=sys.stderr)
        return 1
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: *** {report_path}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(raw, dict):
        print(f"ERROR: *** must contain a JSON object", file=sys.stderr)
        return 2
    try:
        lat, lon = resolve_site_coordinates(
            default_lat=args.lat,
            default_lon=args.lon,
            source=raw if args.lat is None and args.lon is None else None,
        )
    except SiteCoordinateError as exc:
        print(f"ERROR: ***", file=sys.stderr)
        return 2
    result = AnalysisResult.from_json(str(report_path))
    out = Path(args.output) if args.output else Path(f"evidence_pack_{result.session_id}.zip")
    try:
        pack = export_evidence_pack(
            result,
            out,
            default_lat=lat,
            default_lon=lon,
            include_clips=not args.no_clips,
            clip_cap=args.clip_cap,
            as_zip=not args.dir,
        )
    except SiteCoordinateError as exc:
        print(f"ERROR: ***", file=sys.stderr)
        return 2
    target = pack.zip_path or pack.pack_dir
    print(f"Evidence pack: {target}")
    print(f"  report.json events={len(result.events)} clips={pack.clips_exported} skipped={len(pack.clips_skipped)}")
    print("  Local-only — upload report.json into Rift for judge pins.")
    return 0


def _cmd_coincidence_card(args: argparse.Namespace) -> int:
    """Generate a pasteable investigator card showing ranked cross-modal coincidences."""
    import json

    from judge.core.models import AnalysisResult
    from judge.reporting.coincidence_card import generate_coincidence_card

    report_path = Path(args.report)
    if not report_path.is_file():
        print(f"Report not found: {report_path}", file=sys.stderr)
        return 1
    try:
        result = AnalysisResult.from_json(str(report_path))
    except Exception as exc:
        print(f"ERROR: *** {report_path}: {exc}", file=sys.stderr)
        return 2
    
    # Determine output format
    format = "markdown"
    if args.format == "html":
        format = "html"
    
    # Generate the card
    output_path = Path(args.output) if args.output else None
    card = generate_coincidence_card(
        result,
        output_path=output_path,
        format=format,
        max_coincidences=args.max_coincidences,
    )
    
    if output_path:
        print(f"Coincidence card written to: {output_path}")
    else:
        print(card)
    
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="judge",
        description="JUDGE — Joint Unconventional Data & Geophysical Examination",
    )
    sub = parser.add_subparsers(dest="command")

    gui_p = sub.add_parser("gui", help="Launch the desktop GUI")
    gui_p.set_defaults(func=_cmd_gui)

    ver_p = sub.add_parser("version", help="Print the installed version")
    ver_p.set_defaults(func=_cmd_version)

    demo_p = sub.add_parser("demo", help="Generate synthetic data and run the full pipeline")
    demo_p.add_argument("--duration", type=float, default=20.0, help="Synthetic clip length in seconds")
    demo_p.add_argument("--output-dir", default="demo_data", help="Directory for generated demo files")
    demo_p.add_argument("--report", default="reports/demo_report", help="Report path without required suffix")
    demo_p.add_argument("--format", choices=["pdf", "markdown", "json", "all"], default="all")
    demo_p.add_argument("--sensitivity", type=float, default=0.50)
    demo_p.add_argument("--min-duration", type=float, default=0.06)
    demo_p.add_argument("--window", type=float, default=1.8)
    demo_p.set_defaults(func=_cmd_demo)

    an_p = sub.add_parser("analyze", help="Run headless analysis on files or directories")
    an_p.add_argument("paths", nargs="+", help="Files or directories to analyze")
    an_p.add_argument("--output", "-o", help="Report output path (suffix added from --format)")
    an_p.add_argument("--format", choices=["pdf", "markdown", "json", "all"], default="all")
    an_p.add_argument("--sensitivity", type=float, default=0.50)
    an_p.add_argument("--min-duration", type=float, default=0.06)
    an_p.add_argument("--window", type=float, default=1.8)
    an_p.add_argument("--top", type=int, default=12, help="How many ranked events to print")
    an_p.add_argument("--no-recursive", action="store_true", help="Do not recurse into directories")
    an_p.set_defaults(func=_cmd_analyze)


    ep_p = sub.add_parser(
        "evidence-pack",
        help="Export a local Judge→Rift evidence pack (report + shapes + clips + README)",
    )
    ep_p.add_argument("report", help="Path to Judge AnalysisResult JSON (from analyze/demo/report)")
    ep_p.add_argument(
        "-o",
        "--output",
        help="Output zip path (default: evidence_pack_<session>.zip) or directory with --dir",
    )
    ep_p.add_argument("--lat", type=float, default=None, help="Site latitude (must be paired with --lon; finite, [-90, 90])")
    ep_p.add_argument("--lon", type=float, default=None, help="Site longitude (must be paired with --lat; finite, [-180, 180])")
    ep_p.add_argument("--no-clips", action="store_true", help="Skip evidence clip extraction")
    ep_p.add_argument("--clip-cap", type=int, default=30, help="Max clips to export (default 30)")
    ep_p.add_argument(
        "--dir",
        action="store_true",
        help="Write an unpacked directory (instead of a zip)",
    )
    ep_p.set_defaults(func=_cmd_evidence_pack)

    cc_p = sub.add_parser(
        "coincidence-card",
        help="Generate a pasteable investigator card showing ranked cross-modal coincidences",
    )
    cc_p.add_argument("report", help="Path to Judge AnalysisResult JSON (from analyze/demo/report)")
    cc_p.add_argument(
        "-o",
        "--output",
        help="Output file path (default: print to stdout)",
    )
    cc_p.add_argument(
        "--format",
        choices=["markdown", "html"],
        default="markdown",
        help="Output format (default: markdown)",
    )
    cc_p.add_argument(
        "--max-coincidences",
        type=int,
        default=10,
        help="Maximum number of coincidences to include (default: 10)",
    )
    cc_p.set_defaults(func=_cmd_coincidence_card)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return _cmd_gui(argparse.Namespace())
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    return int(func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
