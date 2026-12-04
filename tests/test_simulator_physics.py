"""Physics contract tests for the printguard 2.5D simulator.

Synthetic jobs are emitted as plain G-code with correct filament-flow maths, so
the assertions exercise the real thresholds: 80 mm/s skins, 6 s layer cooling,
25 mm3/s volumetric flow, 700 mm3 polymer flush, and bed bounds.

Standard library only; skips with an explicit reason while src/printguard is
absent.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
from pathlib import Path

import pytest


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - bare checkout only
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


simulator = _require("printguard.simulator")

PROFILE = "generic_corexy_256"
BED = 256.0
CENTER = BED / 2.0
FILAMENT_AREA = 2.405  # mm^2 cross-section of 1.75 mm filament
LAYER_HEIGHT = 0.2
LINE_WIDTH = 0.45

_MISSING = object()


# --------------------------------------------------------------------------
# result accessors
# --------------------------------------------------------------------------
def _get(obj, *names, default=_MISSING):
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
        elif hasattr(obj, name):
            return getattr(obj, name)
    if default is not _MISSING:
        return default
    raise AssertionError(f"expected one of {names!r} on {type(obj).__name__}")


def _findings(result):
    return list(_get(result, "findings", "issues", "diagnostics"))


def _finding_code(finding):
    return str(_get(finding, "code", "kind", "id", "rule")).upper()


def _finding_severity(finding):
    return str(_get(finding, "severity", "level", "status")).upper()


def _has(result, code, severity=None):
    code = code.upper()
    for finding in _findings(result):
        if code in _finding_code(finding):
            if severity is None or _finding_severity(finding).startswith(severity):
                return True
    return False


def _fail_count(result):
    return sum(1 for f in _findings(result) if _finding_severity(f).startswith("FAIL"))


def _verdict(result):
    return str(_get(result, "verdict", "status", "result")).upper()


def _blob(obj):
    try:
        return json.dumps(obj, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return repr(obj)


def _simulate(gcode, **extra):
    for name in ("simulate", "simulate_gcode", "analyse", "analyze", "run"):
        fn = getattr(simulator, name, None)
        if callable(fn):
            kwargs = {"profile": PROFILE}
            kwargs.update(extra)
            try:
                return fn(gcode, **kwargs)
            except TypeError:
                return fn(gcode)
    pytest.fail("printguard.simulator exposes no simulation entrypoint")


# --------------------------------------------------------------------------
# synthetic G-code emitter
# --------------------------------------------------------------------------
class Job:
    """Minimal absolute-mode G-code emitter with correct extrusion maths."""

    def __init__(self, feed=1200.0, layer_height=LAYER_HEIGHT, width=LINE_WIDTH):
        self.feed = float(feed)
        self.layer_height = float(layer_height)
        self.width = float(width)
        self.x = 0.0
        self.y = 0.0
        self.e = 0.0
        self.lines = [
            "; printguard synthetic job",
            "M104 S210",
            "M140 S60",
            "M82",
            "G90",
            "G28",
            "G92 E0",
        ]

    def text(self):
        return "\n".join(self.lines) + "\n"

    def comment(self, value):
        self.lines.append(f"; {value}")

    def raw(self, *lines):
        self.lines.extend(lines)

    def z(self, value, feed=600):
        self.lines.append(f"G1 Z{value:.3f} F{feed}")
        self.z_value = float(value)

    def travel(self, x, y, feed=6000):
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
        self.x, self.y = float(x), float(y)

    def line(self, x, y, feed=None, width=None, height=None, flow=1.0):
        feed = self.feed if feed is None else float(feed)
        width = self.width if width is None else float(width)
        height = self.layer_height if height is None else float(height)
        distance = math.hypot(x - self.x, y - self.y)
        self.e += distance * width * height * flow / FILAMENT_AREA
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} E{self.e:.5f} F{feed:.0f}")
        self.x, self.y = float(x), float(y)

    def square(self, size, cx=CENTER, cy=CENTER, feed=None):
        half = size / 2.0
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
        self.travel(x0, y0)
        self.line(x1, y0, feed=feed)
        self.line(x1, y1, feed=feed)
        self.line(x0, y1, feed=feed)
        self.line(x0, y0, feed=feed)

    def fill(self, size, step=10.0, cx=CENTER, cy=CENTER, feed=None):
        half = size / 2.0
        offset = -half + step / 2.0
        flip = False
        while offset < half:
            y = cy + offset
            a = cx - half + 2.0
            b = cx + half - 2.0
            if flip:
                a, b = b, a
            self.travel(a, y)
            self.line(b, y, feed=feed)
            offset += step
            flip = not flip


def clean_cube(size=60.0, layers=8, feed=1200.0):
    """A slow, in-bounds cube: ~12 s per layer, light filament, no fast skin."""
    job = Job(feed=feed)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(size, feed=feed)
        job.comment("TYPE:Internal infill")
        job.fill(size, step=12.0, feed=feed)
    job.comment("TYPE:Top surface")
    job.fill(size, step=8.0, feed=feed)
    return job.text()


def fast_dark_top_skin(size=60.0, layers=6, skin_feed=12000.0):
    """200 mm/s top surface, intended to ripple when the filament is dark."""
    job = Job(feed=1200.0)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(size, feed=1200.0)
    job.comment("TYPE:Top surface")
    job.fill(size, step=6.0, feed=skin_feed)
    return job.text()


def floating_arch(gap=15.0):
    """A 15 mm extrusion bridge printed with nothing underneath it."""
    job = Job(feed=1200.0)
    for index in range(70):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.square(10.0, cx=60.0, cy=60.0, feed=1200.0)
    job.z(15.0)
    job.travel(180.0, CENTER)
    job.comment("TYPE:Outer wall")
    job.line(180.0 + gap, CENTER, feed=1200.0)
    return job.text()


def chamfer_column(layers=12, base=120.0, step=0.1):
    """0.1 mm per side per layer: a 0.2 mm overhang step each layer."""
    job = Job(feed=1200.0)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(base + 2.0 * step * index, feed=1200.0)
    return job.text()


def crash_job():
    """Tall tower plus a low-Z sweep through it, then an impossible gantry Z."""
    job = Job(feed=1200.0)
    for index in range(1, 31):
        job.z(float(index), feed=600)
        job.comment("TYPE:Outer wall")
        job.square(8.0, cx=12.0, cy=12.0, feed=1200.0)
    job.z(1.0, feed=600)
    job.travel(12.0, 12.0)          # head sweeps into the printed tower
    job.raw("G1 Z400.0 F600")       # beyond any 256 mm gantry
    return job.text()


def out_of_bounds_job():
    job = Job(feed=1200.0)
    job.z(LAYER_HEIGHT)
    job.square(40.0, feed=1200.0)
    job.travel(999.0, CENTER)
    return job.text()


def high_flow_job(speed=12000.0, width=0.6, height=0.3):
    """0.6 x 0.3 mm bead at 200 mm/s == 36 mm3/s, over the 25 mm3/s limit."""
    job = Job(feed=speed, width=width, layer_height=height)
    job.z(height)
    job.travel(CENTER - 25.0, CENTER)
    job.comment("TYPE:Outer wall")
    job.line(CENTER + 25.0, CENTER, feed=speed, width=width, height=height)
    return job.text()


def spire_job():
    """2 mm spire; ~8 mm of path at 100 mm/s is far below 6 s of cooling."""
    job = Job(feed=6000.0)
    for index in range(3):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.square(2.0, feed=6000.0)
    job.z(15.0)
    job.comment("TYPE:Outer wall")
    job.square(2.0, feed=6000.0)
    return job.text()


def low_flush_job():
    """PLA -> PETG swap with only 300 mm3 of purge (L125 * 2.405 = 300.6 mm3)."""
    job = Job(feed=1200.0)
    job.raw(
        "; filament_type = PLA",
        "; filament_type = PETG",
        "; filament: PLA,PETG",
        "M620 S0A",
        "T0",
        "M620.10 A0 L125",
    )
    job.z(LAYER_HEIGHT)
    job.comment("TYPE:Outer wall")
    job.square(40.0, feed=1200.0)
    job.raw("M620 S1A", "T1", "M620.10 A1 L125", "; filament_type = PETG")
    job.z(round(LAYER_HEIGHT * 2, 3))
    job.square(40.0, feed=1200.0)
    return job.text()


# --------------------------------------------------------------------------
# verdict and findings
# --------------------------------------------------------------------------
def test_clean_cube_passes_with_zero_failures():
    result = _simulate(clean_cube())
    assert _verdict(result) == "PASS"
    assert _fail_count(result) == 0
    assert not _has(result, "FLOATING_EXTRUSION", "FAIL")
    assert not _has(result, "OUT_OF_BOUNDS", "FAIL")


def test_fast_dark_top_skin_warns_top_skin_ripple():
    result = _simulate(fast_dark_top_skin(), dark_filament=True)
    assert _has(result, "TOP_SKIN_RIPPLE", "WARN")


def test_light_fast_top_skin_does_not_warn():
    result = _simulate(fast_dark_top_skin(), dark_filament=False)
    assert not _has(result, "TOP_SKIN_RIPPLE", "WARN")


def test_mid_air_arch_flags_floating_extrusion():
    result = _simulate(floating_arch())
    assert _has(result, "FLOATING_EXTRUSION", "FAIL")
    assert _verdict(result) == "FAIL"


def test_small_chamfer_step_passes_cleanly():
    result = _simulate(chamfer_column())
    assert not _has(result, "FLOATING_EXTRUSION")
    assert _verdict(result) == "PASS"
    assert _fail_count(result) == 0


def test_toolhead_or_gantry_crash_is_a_fail():
    result = _simulate(crash_job())
    crashed = _has(result, "COLLISION_TOOLHEAD", "FAIL") or _has(
        result, "COLLISION_GANTRY", "FAIL"
    )
    assert crashed, f"expected a collision finding, got {_blob(_findings(result))}"
    assert _verdict(result) == "FAIL"


def test_out_of_bounds_xy_is_a_fail():
    result = _simulate(out_of_bounds_job())
    assert _has(result, "OUT_OF_BOUNDS", "FAIL")
    assert _verdict(result) == "FAIL"


def test_excessive_volumetric_flow_is_flagged():
    result = _simulate(high_flow_job())
    assert _has(result, "OVER_VOLUMETRIC_FLOW")


def test_allowed_volumetric_flow_is_not_flagged():
    job = Job(feed=2400.0, width=0.45, layer_height=0.2)  # 7.2 mm3/s
    job.z(LAYER_HEIGHT)
    job.travel(CENTER - 25.0, CENTER)
    job.line(CENTER + 25.0, CENTER, feed=2400.0)
    result = _simulate(job.text())
    assert not _has(result, "OVER_VOLUMETRIC_FLOW")


def test_tiny_spire_flags_short_layer_cool_time():
    result = _simulate(spire_job())
    assert _has(result, "SHORT_LAYER_COOL_TIME")


def test_low_flush_polymer_mix_is_flagged():
    result = _simulate(low_flush_job(), materials=("PLA", "PETG"))
    assert _has(result, "LOW_FLUSH_POLYMER_MIX")


def test_high_flush_polymer_mix_is_not_flagged():
    job = Job(feed=1200.0)
    job.raw(
        "; filament_type = PLA",
        "; filament_type = PETG",
        "M620 S0A",
        "T0",
        "M620.10 A0 L900",
    )
    job.z(LAYER_HEIGHT)
    job.square(40.0, feed=1200.0)
    job.raw("M620 S1A", "T1", "M620.10 A1 L900")
    job.z(round(LAYER_HEIGHT * 2, 3))
    job.square(40.0, feed=1200.0)
    result = _simulate(job.text(), materials=("PLA", "PETG"))
    assert not _has(result, "LOW_FLUSH_POLYMER_MIX")


# --------------------------------------------------------------------------
# animation trace
# --------------------------------------------------------------------------
def test_animation_trace_is_populated():
    trace = _get(_simulate(clean_cube()), "animation_trace")
    assert trace, "animation_trace must carry at least one frame"
    assert len(list(trace)) > 0


def test_animation_trace_preserves_crash_events():
    result = _simulate(crash_job())
    trace = _get(result, "animation_trace")
    assert trace
    blob = _blob(trace).upper()
    assert "COLLISION" in blob, f"crash not present in trace: {blob[:400]}"


# --------------------------------------------------------------------------
# s2 regression parity: 2.5D layer maths is deterministic and read-only
#
# The renderer must never be able to change physics. These tests freeze the
# layer maths twice: first by repeating simulate() on the same G-code, second
# by snapshotting every physics field around the viewer3d and visualize
# renderers. Optional presentation modules skip with a reason instead of
# skipping the whole module, so the physics contract above always runs.
# --------------------------------------------------------------------------
def _optional_module(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError:  # pragma: no cover - bare checkout only
        return None


viewer3d = _optional_module("printguard.viewer3d")
visualize = _optional_module("printguard.visualize")
parser_module = _optional_module("printguard.parser")


def _need(module, module_name):
    if module is None:  # pragma: no cover - bare checkout only
        pytest.skip(f"{module_name} is not implemented in src/")
    return module


_JOBS = {
    "clean_cube": clean_cube,
    "floating_arch": floating_arch,
    "crash_job": crash_job,
    "spire_job": spire_job,
    "low_flush_job": low_flush_job,
}

_PER_LAYER_SIDE_MM = 40.0
_PER_LAYER_PERIMETER_MM = 4.0 * _PER_LAYER_SIDE_MM
_CONTROL_LAYERS = 6
_CONTROL_PATH_MM = _PER_LAYER_PERIMETER_MM * _CONTROL_LAYERS


def _finding_signature(result):
    return [
        (_finding_code(finding), _finding_severity(finding), _get(finding, "layer"))
        for finding in _findings(result)
    ]


def _physics_snapshot(result):
    """Deep snapshot of every physics output the renderers could touch."""

    findings = [
        {
            "code": _finding_code(finding),
            "severity": _finding_severity(finding),
            "layer": _get(finding, "layer"),
            "x_mm": _get(finding, "x_mm", "x", default=None),
            "y_mm": _get(finding, "y_mm", "y", default=None),
            "z_mm": _get(finding, "z_mm", "z", default=None),
            "message": _get(finding, "message", "text", default=None),
            "metrics": copy.deepcopy(_get(finding, "metrics", "data", default={})),
        }
        for finding in _findings(result)
    ]
    return {
        "verdict": _verdict(result),
        "layer_count": _get(result, "layer_count"),
        "move_count": _get(result, "move_count"),
        "stats": copy.deepcopy(_get(result, "stats", default={})),
        "heightmap_grid": copy.deepcopy(_get(result, "heightmap_grid", default=[])),
        "min_clearance_mm": _get(result, "min_clearance_mm"),
        "estimated_time_s": _get(result, "estimated_time_s"),
        "findings": findings,
        "animation_trace": copy.deepcopy(_get(result, "animation_trace", default=[])),
        "risk_points": copy.deepcopy(_get(result, "risk_points", default=[])),
    }


def control_square_job(layers=_CONTROL_LAYERS, side=_PER_LAYER_SIDE_MM):
    """Six stacked 40 mm squares: 960 mm of extruded path at a 0.45 x 0.2 bead."""

    job = Job(feed=1200.0)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(side, feed=1200.0)
    return job.text()


# -- 1. repeat parity -------------------------------------------------------
@pytest.mark.parametrize("job_name", sorted(_JOBS))
def test_simulate_is_bit_identical_across_repeat_runs(job_name):
    """Two simulate() runs on the same G-code must agree on every physics field."""

    gcode = _JOBS[job_name]()

    first = _simulate(gcode)
    second = _simulate(gcode)

    assert _get(first, "layer_count") == _get(second, "layer_count")
    assert _get(first, "move_count") == _get(second, "move_count")
    assert _verdict(first) == _verdict(second)
    assert _get(first, "min_clearance_mm") == _get(second, "min_clearance_mm")
    assert _get(first, "estimated_time_s") == _get(second, "estimated_time_s")
    assert _get(first, "heightmap_grid") == _get(second, "heightmap_grid")
    assert _finding_signature(first) == _finding_signature(second)

    first_stats = _get(first, "stats", default={})
    second_stats = _get(second, "stats", default={})
    assert first_stats == second_stats, "stats dict drifted between repeat runs"
    # Extrusion total: the physics number, not a wall clock, so it must repeat.
    assert first_stats.get("filament_mm") == second_stats.get("filament_mm")
    assert first_stats.get("extruded_mm3") == second_stats.get("extruded_mm3")
    # Per-layer cooling times are only projected into stats when present; the
    # full stats comparison above guards them either way.
    assert first_stats.get("layer_times_s") == second_stats.get("layer_times_s")


# -- 2. viewer3d / visualize non-mutation parity ----------------------------
@pytest.mark.parametrize("job_name", ["clean_cube", "crash_job"])
def test_viewer_rendering_does_not_mutate_simulator_physics(job_name, tmp_path):
    """Rendering payloads, HTML inspectors and a heatmap must not touch sim."""

    viewer = _need(viewer3d, "printguard.viewer3d")
    visual = _need(visualize, "printguard.visualize")

    gcode = _JOBS[job_name]()
    sim = _simulate(gcode)

    before = _physics_snapshot(sim)
    payload_before = copy.deepcopy(viewer.build_viewer_payload(sim))

    viewer.build_viewer_payload(sim)
    viewer.render_3d_html_inspector(sim, tmp_path / "p3d.html", mode="3d")
    viewer.render_3d_html_inspector(sim, tmp_path / "p2d.html", mode="2d")
    visual.render_html_inspector(sim, tmp_path / "vis.html")
    png_path = visual.render_heatmap_png(sim, tmp_path / "heat.png")

    after = _physics_snapshot(sim)
    assert after == before, "rendering mutated the simulated physics"
    assert viewer.build_viewer_payload(sim) == payload_before

    for name in ("p3d.html", "p2d.html", "vis.html"):
        written = tmp_path / name
        assert written.exists() and written.stat().st_size > 0, f"{name} not written"
    assert Path(png_path).exists()
    assert Path(png_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # A fresh simulate() after rendering still reports the same physics.
    fresh = _simulate(gcode)
    assert _get(fresh, "layer_count") == _get(sim, "layer_count")
    fresh_stats = _get(fresh, "stats", default={})
    assert fresh_stats.get("filament_mm") == before["stats"].get("filament_mm")
    assert fresh_stats.get("extruded_mm3") == before["stats"].get("extruded_mm3")
    assert _finding_signature(fresh) == _finding_signature(sim)


# -- 3. analytical layer count and extrusion maths -------------------------
def test_analytical_layer_count_and_extrusion_total_are_exact():
    """960 mm of 0.45 x 0.2 bead over 6 layers is 6 layers and 35.925 mm filament."""

    viewer = _need(viewer3d, "printguard.viewer3d")
    parser = _need(parser_module, "printguard.parser")

    gcode = control_square_job()
    sim = _simulate(gcode)

    assert _get(sim, "layer_count") == _CONTROL_LAYERS, "layer stacking is wrong"

    parsed = parser.parse_gcode(gcode)
    parsed_total_mm = sum(float(move.extrude_mm) for move in parsed.moves)
    analytical_mm = _CONTROL_PATH_MM * LINE_WIDTH * LAYER_HEIGHT / FILAMENT_AREA

    # The emitted E values are quantised to 5 decimals; 960 mm of path is exact.
    assert parsed_total_mm == pytest.approx(analytical_mm, abs=1e-3)
    assert parsed_total_mm == pytest.approx(
        _CONTROL_PATH_MM * LINE_WIDTH * LAYER_HEIGHT / FILAMENT_AREA, rel=1e-6
    )

    stats = _get(sim, "stats", default={})
    # stats["filament_mm"] is reported to 2 decimals, so allow a half cent
    # (0.005 mm) of reporting quantisation around the analytical total.
    assert stats["filament_mm"] == pytest.approx(analytical_mm, abs=5e-3)
    assert stats["filament_mm"] == round(parsed_total_mm, 2)
    assert stats["extruded_mm3"] == pytest.approx(
        parsed_total_mm * FILAMENT_AREA, abs=0.01
    )

    assert stats["bed_max_z_mm"] == pytest.approx(
        LAYER_HEIGHT * _CONTROL_LAYERS, abs=1e-4
    )
    assert viewer.build_viewer_payload(sim)["meta"]["layers"] == _get(
        sim, "layer_count"
    )


def test_brim_suppression_ignores_config_comments_and_respects_brim_feature():
    """Config comments never suppress CORNER_WARP_RISK; real FEATURE: Brim does."""

    def _wide_slab(with_brim_feature: bool) -> str:
        job = Job(feed=1200.0)
        job.comment("brim_type = auto_brim")
        job.comment("brim_width = 5")
        for idx in range(5):
            job.comment("CHANGE_LAYER")
            job.z(round(LAYER_HEIGHT * (idx + 1), 3))
            if idx == 0 and with_brim_feature:
                job.comment("FEATURE: Brim")
                job.square(184.0, feed=1200.0)
            job.comment("FEATURE: Outer wall")
            job.square(180.0, feed=1200.0)
        return job.text()

    no_brim = _simulate(_wide_slab(with_brim_feature=False), profile="bambu_p2s")
    assert _has(no_brim, "CORNER_WARP_RISK")
    assert _get(no_brim, "stats", default={}).get("brim_detected") is False

    with_brim = _simulate(_wide_slab(with_brim_feature=True), profile="bambu_p2s")
    assert not _has(with_brim, "CORNER_WARP_RISK")
    assert _get(with_brim, "stats", default={}).get("brim_detected") is True


def test_thin_tall_wall_collapse_flags_fin_and_skips_solid_block():
    """Isolated 1-cell tall ridges trigger THIN_TALL_WALL_COLLAPSE; solid blocks do not."""

    fin = Job(feed=1200.0)
    for idx in range(60):
        fin.comment("CHANGE_LAYER")
        fin.z(round(LAYER_HEIGHT * (idx + 1), 3))
        fin.comment("FEATURE: Outer wall")
        fin.travel(100.0, CENTER)
        fin.line(120.0, CENTER, feed=1200.0)
    sim_fin = _simulate(fin.text(), profile="bambu_p2s")
    assert _has(sim_fin, "THIN_TALL_WALL_COLLAPSE", severity="WARN")

    solid = Job(feed=1200.0)
    for idx in range(60):
        solid.comment("CHANGE_LAYER")
        solid.z(round(LAYER_HEIGHT * (idx + 1), 3))
        solid.comment("FEATURE: Outer wall")
        for y_off in range(-5, 6):
            solid.travel(100.0, CENTER + float(y_off))
            solid.line(120.0, CENTER + float(y_off), feed=1200.0)
    sim_solid = _simulate(solid.text(), profile="bambu_p2s")
    assert not _has(sim_solid, "THIN_TALL_WALL_COLLAPSE")


def test_coarse_stair_step_top_flags_coarse_shallow_slope_and_skips_fine():
    """0.20 mm shallow slopes trigger COARSE_STAIR_STEP_TOP; 0.10 mm slopes do not."""

    def _ramp_job(layer_dz: float) -> str:
        job = Job(feed=1200.0, layer_height=layer_dz)
        layers = int(round(5.0 / layer_dz))
        for idx in range(layers):
            zl = round(layer_dz * (idx + 1), 3)
            job.comment("CHANGE_LAYER")
            job.z(zl)
            job.comment("FEATURE: Top surface")
            if zl <= 3.0:
                x_end = 130.0
            else:
                x_end = max(111.0, min(130.0, 130.0 - (zl - 3.0) / 0.10))
            for iy in range(110, 131):
                job.travel(110.0, float(iy))
                job.line(x_end, float(iy), feed=1200.0)
        return job.text()

    coarse_sim = _simulate(_ramp_job(0.20), profile="bambu_p2s")
    assert _has(coarse_sim, "COARSE_STAIR_STEP_TOP", severity="WARN")

    fine_sim = _simulate(_ramp_job(0.10), profile="bambu_p2s")
    assert not _has(fine_sim, "COARSE_STAIR_STEP_TOP")


def _write_test_3mf(
    dest: Path,
    *,
    project_settings: dict,
    model_settings_xml: str = "<config/>",
    tool_swap: bool = False,
    zero_xy_deretract_at: tuple[float, float] | None = None,
) -> Path:
    import json
    import zipfile

    job = Job(feed=1200.0)
    for idx in range(3):
        if tool_swap and idx == 0:
            job.raw("T0")
        elif tool_swap and idx == 1:
            job.raw("T1")
        job.comment("CHANGE_LAYER")
        job.z(round(LAYER_HEIGHT * (idx + 1), 3))
        if zero_xy_deretract_at is not None and idx == 1:
            zx, zy = zero_xy_deretract_at
            job.travel(zx, zy)
            job.comment("FEATURE: Outer wall")
            job.e += 0.8
            job.raw(f"G1 X{zx:.3f} Y{zy:.3f} E{job.e:.5f} F1200")
        else:
            job.comment("FEATURE: Outer wall")
        job.square(180.0, feed=1200.0)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", job.text().encode("utf-8"))
        zf.writestr("Metadata/project_settings.config", json.dumps(project_settings).encode("utf-8"))
        zf.writestr("Metadata/model_settings.config", model_settings_xml.encode("utf-8"))
    return dest


def test_3mf_prime_tower_overlap_and_settings_drift_gates(tmp_path):
    """3MF gates catch GUI prime-tower overlap and A1/A2 settings drift, while ignoring zero-XY deretractions."""

    overlap_mf = _write_test_3mf(
        tmp_path / "overlap.3mf",
        project_settings={
            "print_settings_id": "0.20mm Standard @BBL P2S",
            "enable_prime_tower": "0",
            "prime_tower_width": "35",
            "wipe_tower_x": ["165"],
            "wipe_tower_y": ["206.362"],
            "different_settings_to_system": ["", "", ""],
            "filament_colour": ["#8B9196", "#FFF144"],
        },
    )
    sim_ov = _simulate(overlap_mf, profile="bambu_p2s")
    assert _verdict(sim_ov) == "FAIL"
    assert _has(sim_ov, "PRIME_TOWER_OVERLAP", severity="FAIL")
    ov_findings = [f for f in sim_ov.findings if f.code == "PRIME_TOWER_OVERLAP"]
    assert ov_findings[0].x_mm is not None and ov_findings[0].y_mm is not None and ov_findings[0].z_mm is not None
    assert _has(sim_ov, "SLICER_PROJECT_SETTINGS_DRIFT", severity="FAIL")

    drift_a1_mf = _write_test_3mf(
        tmp_path / "drift_a1.3mf",
        project_settings={
            "print_settings_id": "0.20mm Standard @BBL P2S",
            "enable_prime_tower": "0",
            "prime_tower_width": "8",
            "wipe_tower_x": ["244"],
            "wipe_tower_y": ["244"],
            "different_settings_to_system": ["", "", ""],
            "filament_colour": ["#8B9196", "#FFF144"],
        },
    )
    sim_a1 = _simulate(drift_a1_mf, profile="bambu_p2s")
    assert _verdict(sim_a1) == "FAIL"
    assert not _has(sim_a1, "PRIME_TOWER_OVERLAP")
    assert _has(sim_a1, "SLICER_PROJECT_SETTINGS_DRIFT", severity="FAIL")

    drift_a2_mf = _write_test_3mf(
        tmp_path / "drift_a2.3mf",
        project_settings={
            "print_settings_id": "Custom Preset @BBL P2S",
            "enable_prime_tower": "1",
            "prime_tower_width": "8",
            "wipe_tower_x": ["244"],
            "wipe_tower_y": ["244"],
            "different_settings_to_system": ["enable_prime_tower", "", ""],
            "filament_colour": ["#8B9196", "#FFF144"],
        },
        tool_swap=True,
    )
    sim_a2 = _simulate(drift_a2_mf, profile="bambu_p2s")
    assert _verdict(sim_a2) == "FAIL"
    assert not _has(sim_a2, "PRIME_TOWER_OVERLAP")
    assert _has(sim_a2, "SLICER_PROJECT_SETTINGS_DRIFT", severity="FAIL")

    clean_mf = _write_test_3mf(
        tmp_path / "clean.3mf",
        project_settings={
            "print_settings_id": "Custom Preset @BBL P2S",
            "enable_prime_tower": "0",
            "prime_tower_width": "8",
            "wipe_tower_x": ["244"],
            "wipe_tower_y": ["244"],
            "different_settings_to_system": ["enable_prime_tower;prime_tower_width;wipe_tower_x;wipe_tower_y", "", ""],
            "filament_colour": ["#8B9196", "#FFF144"],
        },
        zero_xy_deretract_at=(245.0, 245.0),
    )
    sim_ok = _simulate(clean_mf, profile="bambu_p2s")
    assert not [f for f in sim_ok.findings if f.severity == "FAIL"]
    assert not _has(sim_ok, "PRIME_TOWER_OVERLAP")
    assert not _has(sim_ok, "SLICER_PROJECT_SETTINGS_DRIFT")
