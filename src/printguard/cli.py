"""Command line interface for PrintGuard.

Exit codes are stable so the CLI can gate a slicer pipeline or a CI job:

=====  ===========================================================
``0``  the command ran and the result is inside the permitted risk
``1``  the command ran and the result is not a clean pass
``2``  bad input, unreadable file, or an unsupported argument
``3``  a ``gate``/``--fail-on-error`` FAIL or BLOCK
=====  ===========================================================

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import demo as demo_module
from .compare import admissibility_gate, batch_simulate, diff_simulations
from .fixer import fix_gcode
from .packer import pack_parts
from .parser import sanitize_terminal_text as _clean
from .profiles import PROFILES, list_profiles
from .simulator import simulate

__all__ = ["main", "build_parser"]

_PROFILE_HELP = "printer profile id (see 'printguard profiles')"


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _render_heatmap(simulation, path) -> str:
    try:
        from .visualize import render_heatmap_png
    except (ImportError, AttributeError):
        return demo_module.render_heatmap_png(simulation, path)
    try:
        return str(render_heatmap_png(simulation, str(path)))
    except TypeError:  # pragma: no cover - older signature
        return demo_module.render_heatmap_png(simulation, path)


def _render_tracker(simulation, path, *, title: str | None = None) -> str:
    try:
        from .visualize import render_html_inspector
    except (ImportError, AttributeError):
        return demo_module.render_tracker_html(simulation, path, title=title)
    try:
        return str(render_html_inspector(simulation, str(path), title=title))
    except TypeError:  # pragma: no cover - older signature
        return demo_module.render_tracker_html(simulation, path, title=title)


def _emit_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _error(message: str, as_json: bool) -> int:
    if as_json:
        _emit_json({"ok": False, "error": message})
    else:
        print(f"printguard: error: {_clean(message)}", file=sys.stderr)
    return 2


def _verdict_exit(verdict: str, fail_on_error: bool) -> int:
    """Exit 3 only when the caller asked the verdict to be fatal.

    Without ``--fail-on-error`` a report is information, not a failure, so the
    command exits 0. This keeps the documented contract: 0 ran, 2 error, 3
    blocked by ``gate`` or by an explicit ``--fail-on-error``.
    """

    upper = str(verdict or "").upper()
    hard = upper in {"FAIL", "BLOCK", "BLOCKED", "ERROR", "CRITICAL"}
    return 3 if (hard and fail_on_error) else 0


def _print_findings(findings, limit: int = 12) -> None:
    for finding in findings[:limit]:
        get = (
            finding.get
            if isinstance(finding, dict)
            else lambda key, default=None: getattr(finding, key, default)
        )
        severity = _clean(get("severity", "INFO") or "INFO")
        code = _clean(get("code", "?"))
        layer = get("layer", None)
        message = _clean(get("message", ""))
        where = f" L{_clean(layer)}" if layer not in (None, "") else ""
        print(f"  {severity:<4} {code}{where}: {message}")
    if len(findings) > limit:
        print(f"  ... {len(findings) - limit} more finding(s)")


# ---------------------------------------------------------------------------
# argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the ``printguard`` argument parser."""

    parser = argparse.ArgumentParser(
        prog="printguard",
        description=(
            "Fast 2.5D G-code physics, toolhead collision, purge, bed packing, "
            "and pre-print repair. No third-party runtime dependencies."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("sim", help="simulate one .gcode or .3mf file")
    sim.add_argument("file")
    sim.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    sim.add_argument("--heatmap", default=None, help="write a PNG heat map here")
    sim.add_argument("--html", default=None, help="write the Nozzy HTML tracker here")
    sim.add_argument("--title", default=None, help="explicit title for the HTML inspector")
    sim.add_argument("--dark", action="store_true", help="dark filament (lower top-skin limit)")
    sim.add_argument("--json", action="store_true", help="print a JSON report")
    sim.add_argument("--fail-on-error", action="store_true", help="exit 3 on FAIL")

    fix = sub.add_parser("fix", help="write a repaired copy of a .gcode or .3mf file")
    fix.add_argument("file")
    fix.add_argument("-o", "--output", default=None, help="output path for the repair")
    fix.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    fix.add_argument("--json", action="store_true", help="print a JSON report")
    fix.add_argument("--fail-on-error", action="store_true", help="exit 3 if not repaired")

    pack = sub.add_parser("pack", help="pack STL parts around hollow frames")
    pack.add_argument("stls", nargs="+", help="one or more .stl files")
    pack.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    pack.add_argument("--gap", type=float, default=8.0, help="part gap in mm")
    pack.add_argument("--json", action="store_true", help="print a JSON report")

    diff = sub.add_parser("diff", help="compare the cost and risk of two files")
    diff.add_argument("file_a")
    diff.add_argument("file_b")
    diff.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    diff.add_argument("--delta-png", default=None, help="write a delta PNG here")
    diff.add_argument("--json", action="store_true", help="print a JSON report")

    batch = sub.add_parser("batch", help="simulate several files and aggregate")
    batch.add_argument("files", nargs="+")
    batch.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    batch.add_argument("--dark", action="store_true", help="dark filament")
    batch.add_argument("--json", action="store_true", help="print a JSON report")
    batch.add_argument("--fail-on-error", action="store_true", help="exit 3 on a block")

    gate = sub.add_parser("gate", help="emit an admissibility receipt (exit 3 blocks)")
    gate.add_argument("file")
    gate.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    gate.add_argument(
        "--max-risk",
        default="warn",
        choices=("warn", "error", "none"),
        help="highest risk that still passes",
    )
    gate.add_argument("--dark", action="store_true", help="dark filament")
    gate.add_argument("--json", action="store_true", help="print the JSON receipt")

    demo = sub.add_parser("demo", help="render the six-scenario demo gallery")
    demo.add_argument("--out-dir", default="printguard_demo", help="output directory")
    demo.add_argument("--profile", default="bambu_p2s", help=_PROFILE_HELP)
    demo.add_argument("--json", action="store_true", help="print a JSON report")

    profiles = sub.add_parser("profiles", help="list the built-in printer profiles")
    profiles.add_argument("--json", action="store_true", help="print a JSON report")

    return parser


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------


def _cmd_sim(args) -> int:
    result = simulate(
        Path(args.file), profile=args.profile, dark_filament=args.dark
    )
    payload = result.to_dict()
    payload["path"] = str(args.file)
    payload["dark_filament"] = bool(args.dark)
    payload["finding_codes"] = sorted({finding.code for finding in result.findings})
    if args.heatmap:
        payload["heatmap_path"] = _render_heatmap(result, args.heatmap)
    if args.html:
        payload["html_path"] = _render_tracker(result, args.html, title=args.title)

    if args.json:
        _emit_json(payload)
    else:
        print(
            f"{_clean(result.verdict)}  {_clean(args.file)}  "
            f"(profile={_clean(result.profile_id)}, {result.layer_count} layers, "
            f"{result.move_count} moves, est {result.estimated_time_s:.1f} s)"
        )
        if result.findings:
            _print_findings(result.findings)
        else:
            print("  no findings")
        if args.heatmap:
            print(f"  heatmap: {_clean(payload['heatmap_path'])}")
        if args.html:
            print(f"  tracker: {_clean(payload['html_path'])}")
    return _verdict_exit(result.verdict, args.fail_on_error)


def _cmd_fix(args) -> int:
    report = fix_gcode(Path(args.file), args.output, profile=args.profile)
    payload = report.to_dict()
    payload["path"] = str(args.file)
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"fix {_clean(report.before_verdict)} -> {_clean(report.after_verdict)}  "
            f"out: {_clean(report.output_path)}"
        )
        if report.changes:
            for change in report.changes:
                print(f"  - {_clean(change)}")
        else:
            print("  no changes were needed")
    if args.fail_on_error and report.after_verdict != "PASS":
        return 3
    return 0


def _cmd_pack(args) -> int:
    plan = pack_parts(list(args.stls), profile=args.profile, gap_mm=args.gap)
    payload = plan.to_dict()
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"{'ok' if plan.ok else 'incomplete'}  strategy={plan.strategy}  "
            f"plates={len(plan.plates)}"
        )
        for plate in plan.plates:
            print(
                f"  plate {plate['plate']}: "
                f"{len(plate['placements'])} placement(s), "
                f"used {plate['used_width_mm']}x{plate['used_depth_mm']} mm, "
                f"max height {plate['max_height_mm']} mm"
            )
            for placement in plate["placements"]:
                print(
                    f"    {_clean(placement['name'])} at "
                    f"({placement['x_mm']}, {placement['y_mm']}) "
                    f"zone {_clean(placement['zone'])} "
                    f"footprint {placement['footprint_x_mm']}x"
                    f"{placement['footprint_y_mm']} mm"
                )
                for child in placement.get("nested", []):
                    print(
                        f"      nested {_clean(child['name'])} at "
                        f"({child['x_mm']}, {child['y_mm']}) "
                        f"clearance {child['clearance_after_gap_mm']} mm"
                    )
        for note in plan.notes:
            print(f"  note: {_clean(note)}")
    return 0 if plan.ok else 1


def _cmd_diff(args) -> int:
    payload = diff_simulations(
        Path(args.file_a),
        Path(args.file_b),
        profile=args.profile,
        delta_png_path=args.delta_png,
    )
    payload["file_a"] = str(args.file_a)
    payload["file_b"] = str(args.file_b)
    if args.delta_png:
        payload["delta_png_path"] = str(args.delta_png)
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"{payload['verdict_a']} -> {payload['verdict_b']}  "
            f"time {payload['delta_time_s']:+.1f} s  "
            f"filament {payload['delta_filament_g']:+.2f} g  "
            f"cost ${payload['delta_cost_usd']:+.4f}"
        )
        for finding in payload["new_findings"]:
            print(f"  NEW        {_clean(finding.get('code'))}: {_clean(finding.get('message'))}")
        for finding in payload["resolved_findings"]:
            print(f"  RESOLVED   {_clean(finding.get('code'))}: {_clean(finding.get('message'))}")
        if args.delta_png:
            print(f"  delta map: {_clean(payload['delta_png_path'])}")
    return 0


def _cmd_batch(args) -> int:
    payload = batch_simulate(
        [Path(item) for item in args.files],
        profile=args.profile,
        dark_filament=args.dark,
    )
    if args.json:
        _emit_json(payload)
    else:
        summary = payload["summary"]
        print(
            f"{summary['passed']}/{summary['total']} pass, "
            f"{summary['warned']} warn, {summary['blocked']} block, "
            f"{summary['errors']} error"
        )
        for entry in payload["files"]:
            detail = entry.get("error") or f"{entry['finding_count']} finding(s)"
            print(f"  {_clean(entry['verdict']):<5} {_clean(entry['path'])}  {_clean(detail)}")
        totals = payload["totals"]
        print(
            f"  total {totals['time_s']:.1f} s, "
            f"{totals['filament_g']:.2f} g, ${totals['cost_usd']:.4f}"
        )
    if args.fail_on_error and not payload["ok"]:
        return 3
    return 0


def _cmd_gate(args) -> int:
    receipt = admissibility_gate(
        Path(args.file),
        profile=args.profile,
        max_risk=args.max_risk,
        dark_filament=args.dark,
    )
    if args.json:
        _emit_json(receipt)
    else:
        print(
            f"{_clean(receipt['decision'])}  exit={receipt['exit_code']}  "
            f"max_risk={_clean(receipt['max_risk'])}  {_clean(receipt['summary'])}"
        )
        if receipt["findings"]:
            _print_findings(receipt["findings"])
        print(f"  sha256={_clean(receipt['input_sha256']) or '(unreadable)'}")
    return int(receipt["exit_code"])


def _cmd_demo(args) -> int:
    report = demo_module.run_demo_gallery(args.out_dir, profile=args.profile)
    if args.json:
        _emit_json(report)
    else:
        print(f"demo gallery: {_clean(report['output_dir'])}  profile={_clean(report['profile'])}")
        for entry in report["scenarios"]:
            codes = ", ".join(_clean(c) for c in entry["findings"]) or "no findings"
            print(f"  {_clean(entry['verdict']):<5} {_clean(entry['scenario']):<22} {codes}")
            print(f"        heatmap: {_clean(entry['heatmap'])}")
            print(f"        tracker: {_clean(entry['tracker'])}")
    return 0 if report["ok"] else 1


def _cmd_profiles(args) -> int:
    ids = list_profiles()
    if args.json:
        _emit_json({"count": len(ids), "profiles": ids})
        return 0
    print(f"{'id':<22} {'name':<24} {'bed':<12} {'usable':<14} gantry")
    for profile_id in ids:
        profile = PROFILES[profile_id]
        gantry = next(
            (zone.z_min_mm for zone in profile.zones if zone.name == "x_gantry"),
            0.0,
        )
        print(
            f"{profile.id:<22} {profile.name:<24} "
            f"{profile.bed_x_mm:.0f}x{profile.bed_y_mm:.0f}x{profile.bed_z_mm:.0f}"
            f"{'':<3} "
            f"{profile.usable_x_mm:.0f}x{profile.usable_y_mm:.0f}"
            f"{'':<3} {gantry:.0f} mm"
        )
    return 0


_DISPATCH = {
    "sim": _cmd_sim,
    "fix": _cmd_fix,
    "pack": _cmd_pack,
    "diff": _cmd_diff,
    "batch": _cmd_batch,
    "gate": _cmd_gate,
    "demo": _cmd_demo,
    "profiles": _cmd_profiles,
}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run one PrintGuard command and return its process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    handler = _DISPATCH[args.command]
    try:
        return int(handler(args))
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return 130
    except (OSError, ValueError, KeyError) as error:
        return _error(str(error), getattr(args, "json", False))
    except Exception as error:  # noqa: BLE001 - CLI must not traceback
        return _error(f"{type(error).__name__}: {error}", getattr(args, "json", False))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
