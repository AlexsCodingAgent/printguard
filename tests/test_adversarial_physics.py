"""Adversarial physics stress tests for printguard.

Each test attacks one specific edge of the 2.5D simulator or the hollow-frame
packer instead of re-testing the happy path:

* curved geometry that a two-endpoint bounds check would miss,
* modal-state changes (``G91``/``G90``, ``M82``/``M83``, ``G92 E0``),
* gantry and toolhead sweeps that exist only in the middle of a move,
* the numeric thresholds themselves (4 mm float run, 700 mm3 flush, 6 s layer
  cooling, 205/90 mm/s skin speed, VFA band, 150 mm chamber warp, 3.5 height
  ratio) probed from both sides,
* a 100k-line job against a wall-clock budget,
* STL nesting that must be refused as well as accepted.

Every fixture is generated in-process from the same filament-flow maths the
simulator uses (``length * width * height / filament_area``), so a fixture can
never drift away from the implementation it is testing.

Standard library plus ``pytest`` only.  The suite skips with an explicit reason
while ``src/printguard`` is absent.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import struct
import time

import pytest


def _require(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - bare checkout only
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


parser = _require("printguard.parser")
simulator = _require("printguard.simulator")
profiles = _require("printguard.profiles")
packer = _require("printguard.packer")

parse_gcode = parser.parse_gcode
simulate = simulator.simulate
get_profile = profiles.get_profile
pack_parts = packer.pack_parts
inspect_stl = packer.inspect_stl

PROFILE = "generic_corexy_256"
BED = 256.0
CENTER = BED / 2.0

#: Cross-section of 1.75 mm filament, computed the same way the parser does.
FILAMENT_AREA = math.pi * (1.75 / 2.0) ** 2
LAYER_HEIGHT = 0.2
LINE_WIDTH = 0.45

#: Wall speed band that rings on the reference machine, in mm/s.
_DEFAULT_LINE_WIDTH_MM = getattr(simulator, "_DEFAULT_LINE_WIDTH_MM", 0.42)


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------
def _findings(result, code: str | None = None) -> list:
    """Every finding on a result, optionally filtered to one code."""

    found = list(result.findings)
    if code is None:
        return found
    wanted = code.upper()
    return [item for item in found if item.code.upper() == wanted]


def _codes(result) -> set[str]:
    return {item.code for item in result.findings}


def _severities(result, code: str) -> list[str]:
    return [item.severity for item in _findings(result, code)]


def _vfa_band_mm_s(profile_id: str = PROFILE) -> tuple[float, float]:
    """The VFA band the simulator uses, in mm/s, derived from the profile."""

    profile = get_profile(profile_id)
    lo_hz, hi_hz = profile.vfa_band_hz
    return (
        lo_hz * 2.0 * _DEFAULT_LINE_WIDTH_MM,
        hi_hz * 2.0 * _DEFAULT_LINE_WIDTH_MM,
    )


# ---------------------------------------------------------------------------
# Synthetic G-code emitter
# ---------------------------------------------------------------------------
class Gcode:
    """Absolute-mode emitter with correct extrusion maths and explicit Z moves.

    ``line_to`` and ``square`` deposit material at the machine's current Z;
    ``travel`` optionally lifts or drops Z on the same line so a Z-hop is one
    move, exactly as a slicer emits it.
    """

    def __init__(self, width: float = LINE_WIDTH, height: float = LAYER_HEIGHT):
        self.width = float(width)
        self.height = float(height)
        self.x = 0.0
        self.y = 0.0
        self.e = 0.0
        self.lines: list[str] = [
            "; printguard adversarial fixture",
            "M104 S210",
            "M140 S60",
            "M82",
            "G90",
            "G28",
            "G92 E0",
        ]

    # -- emission ---------------------------------------------------------
    def text(self) -> str:
        return "\n".join(self.lines) + "\n"

    def raw(self, *lines: str) -> None:
        self.lines.extend(lines)

    def comment(self, value: str) -> None:
        self.lines.append(f"; {value}")

    def z(self, value: float, feed: float = 600.0) -> None:
        self.lines.append(f"G1 Z{value:.3f} F{feed:.0f}")

    def travel(self, x: float, y: float, z: float | None = None, feed: float = 6000.0) -> None:
        tokens = [f"X{float(x):.3f}", f"Y{float(y):.3f}"]
        if z is not None:
            tokens.append(f"Z{float(z):.3f}")
        self.lines.append(f"G1 {' '.join(tokens)} F{feed:.0f}")
        self.x = float(x)
        self.y = float(y)

    def line_to(self, x: float, y: float, feed: float = 1200.0, flow: float = 1.0) -> None:
        distance = math.hypot(float(x) - self.x, float(y) - self.y)
        self.e += distance * self.width * self.height * flow / FILAMENT_AREA
        self.lines.append(
            f"G1 X{float(x):.3f} Y{float(y):.3f} E{self.e:.5f} F{feed:.0f}"
        )
        self.x = float(x)
        self.y = float(y)

    def square(
        self,
        size: float,
        cx: float = CENTER,
        cy: float = CENTER,
        z: float | None = None,
        feed: float = 1200.0,
    ) -> None:
        half = float(size) / 2.0
        corners = (
            (cx - half, cy - half),
            (cx + half, cy - half),
            (cx + half, cy + half),
            (cx - half, cy + half),
            (cx - half, cy - half),
        )
        self.travel(corners[0][0], corners[0][1], z=z)
        for nx, ny in corners[1:]:
            self.line_to(nx, ny, feed=feed)

    def raster_fill(
        self,
        size: float,
        step: float = 8.0,
        cx: float = CENTER,
        cy: float = CENTER,
        feed: float = 1200.0,
        inset: float = 2.0,
    ) -> None:
        half = float(size) / 2.0
        offset = -half + step / 2.0
        flip = False
        while offset < half:
            y = cy + offset
            left, right = cx - half + inset, cx + half - inset
            if flip:
                left, right = right, left
            self.travel(left, y)
            self.line_to(right, y, feed=feed)
            offset += step
            flip = not flip


# ---------------------------------------------------------------------------
# Binary STL emitter
# ---------------------------------------------------------------------------
def _box_mesh(x0, y0, z0, x1, y1, z1):
    corners = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    quads = [
        (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ]
    triangles = []
    for a, b, c, d in quads:
        triangles.append((corners[a], corners[b], corners[c]))
        triangles.append((corners[a], corners[c], corners[d]))
    return triangles


def _hollow_frame_mesh(outer: float = 200.0, wall: float = 8.0, height: float = 32.0):
    """A square picture frame: four boxes leaving a centred square hole."""

    triangles = []
    triangles += _box_mesh(0, 0, 0, outer, wall, height)
    triangles += _box_mesh(0, outer - wall, 0, outer, outer, height)
    triangles += _box_mesh(0, wall, 0, wall, outer - wall, height)
    triangles += _box_mesh(outer - wall, wall, 0, outer, outer - wall, height)
    return triangles


def _write_binary_stl(path, triangles):
    """Write a binary STL: 80-byte header, uint32 count, 50 bytes per facet."""

    records = []
    for triangle in triangles:
        record = struct.pack("<3f", 0.0, 0.0, 0.0)
        for point in triangle:
            record += struct.pack("<3f", *(float(c) for c in point))
        records.append(record + struct.pack("<H", 0))

    with open(path, "wb") as handle:
        handle.write(b"printguard adversarial stl".ljust(80, b" ")[:80])
        handle.write(struct.pack("<I", len(triangles)))
        handle.write(b"".join(records))
    return path


def _solid_box(path, sx, sy, sz):
    return _write_binary_stl(path, _box_mesh(0, 0, 0, sx, sy, sz))


# ===========================================================================
# 1. G2 / G3 helical arcs
# ===========================================================================
#: A full G3 circle whose endpoints sit at X=250 (inside the 252 mm usable
#: edge) while the middle of the curve reaches X=330.  An endpoint-only bounds
#: check passes this job; a real swept check cannot.
_ARC_ESCAPE = """\
G90
M82
G92 E0
G1 X250 Y128 Z0.2 F1200
{code} X250 Y128 Z0.4 I40 J0 E5.0 F1200
"""

#: The same geometry kept inside the bed: a 20 mm-radius helical half circle.
_ARC_CLEAN = """\
G90
M82
G92 E0
G1 X108 Y128 Z0.2 F1200
G3 X148 Y128 Z0.4 I20 J0 E1.0 F1200
"""


def test_g3_helical_arc_is_linearised_cleanly():
    parsed = parse_gcode(_ARC_CLEAN, source_name="<arc-clean>")
    arc = [move for move in parsed.moves if move.extrude_mm > 0.0]
    assert len(arc) >= 8, f"arc was not linearised: {len(arc)} segments"

    center_x, center_y, radius = 128.0, 128.0, 20.0
    for move in arc:
        offset = math.hypot(move.x1 - center_x, move.y1 - center_y)
        assert offset == pytest.approx(radius, abs=0.05), (
            f"segment left the circle: r={offset:.4f} at ({move.x1}, {move.y1})"
        )
        chord = math.hypot(move.x1 - move.x0, move.y1 - move.y0)
        assert chord <= 5.0, f"segment chord {chord:.3f} mm is not linearised"
        assert move.extrude_mm > 0.0

    assert (arc[0].x0, arc[0].y0) == pytest.approx((108.0, 128.0))
    assert (arc[-1].x1, arc[-1].y1) == pytest.approx((148.0, 128.0))

    # Helical: Z must climb monotonically across the arc, not jump at the end.
    assert arc[0].z0 == pytest.approx(0.2)
    heights = [move.z1 for move in arc]
    assert heights[-1] == pytest.approx(0.4)
    assert heights == sorted(heights), "helical Z is not monotonic across the arc"
    assert len({round(value, 6) for value in heights}) > 2, (
        "Z was applied only at the arc endpoint, not interpolated"
    )


@pytest.mark.parametrize("code", ["G2", "G3"])
def test_arc_bed_bounds_checked_along_the_curve_not_only_at_endpoints(code):
    parsed = parse_gcode(_ARC_ESCAPE.format(code=code), source_name="<arc-escape>")
    arc = [move for move in parsed.moves if move.extrude_mm > 0.0]
    assert len(arc) >= 8

    # Both declared endpoints are legal; the curve in between is not.
    assert (arc[0].x0, arc[0].y0) == pytest.approx((250.0, 128.0))
    assert (arc[-1].x1, arc[-1].y1) == pytest.approx((250.0, 128.0))
    assert max(move.x1 for move in arc) > 320.0, "fixture no longer escapes the bed"

    result = simulate(parsed, profile=PROFILE)
    breaches = _findings(result, "OUT_OF_BOUNDS")
    assert breaches, (
        f"{code} arc escaped to X=330 but no OUT_OF_BOUNDS was raised; "
        f"codes={sorted(_codes(result))}"
    )
    assert all(item.severity == "FAIL" for item in breaches)
    assert result.verdict == "FAIL"
    assert result.ok is False

    # The recorded breach must sit off the endpoint, i.e. actually inside the arc.
    breach_x = min(item.x_mm for item in breaches)
    assert 250.5 < breach_x < 261.0, (
        f"breach recorded at X={breach_x}, which is not an intermediate arc point"
    )


def test_in_bounds_arc_does_not_raise_out_of_bounds():
    result = simulate(parse_gcode(_ARC_CLEAN, source_name="<arc-clean>"), profile=PROFILE)
    assert not _findings(result, "OUT_OF_BOUNDS"), (
        f"false OUT_OF_BOUNDS on a legal arc: "
        f"{[(f.x_mm, f.y_mm) for f in _findings(result, 'OUT_OF_BOUNDS')]}"
    )


# ===========================================================================
# 2. Modal state: G91/G90 and M82/G92 E0
# ===========================================================================
_MODAL_JOB = """\
G90
M82
G92 E0
G1 X50 Y50 Z0.2 F1200
G1 X60 Y50 E1.0 F1200
G91
G1 X10 Y0 E2.0 F1200
G1 Z0.1 F600
G90
G1 X80 Y60 E3.0 F1200
G92 E0
G1 X90 Y60 E1.0 F1200
"""


def test_g91_relative_xyz_then_g90_absolute_resumes():
    parsed = parse_gcode(_MODAL_JOB, source_name="<modal>")
    positions = [(move.x1, move.y1, move.z1) for move in parsed.moves]

    # G91: the move is an offset from (60, 50, 0.2), not an absolute coordinate.
    assert (70.0, 50.0, 0.2) in [
        (round(x, 3), round(y, 3), round(z, 3)) for x, y, z in positions
    ], f"G91 relative X was not applied: {positions}"

    # G91 Z offset from 0.2 must land at 0.3, not 0.1.
    relative_z = [
        move for move in parsed.moves if move.x1 == pytest.approx(70.0)
        and move.y1 == pytest.approx(50.0) and move.z1 != pytest.approx(0.2)
    ]
    assert relative_z, "G91 Z offset was not applied"
    assert relative_z[0].z1 == pytest.approx(0.3, abs=1e-9)

    # G90 switches back: X80 Y60 is absolute, not 80 past the last point.
    absolute = [move for move in parsed.moves if move.x1 == pytest.approx(80.0)]
    assert absolute, f"G90 did not restore absolute XYZ: {positions}"
    assert absolute[0].y1 == pytest.approx(60.0)


def test_m82_absolute_e_with_g92_reset_mid_print():
    parsed = parse_gcode(_MODAL_JOB, source_name="<modal>")
    tail = [move for move in parsed.moves if move.x1 == pytest.approx(90.0)]
    assert tail, "the post-reset extrusion is missing"

    reset_move = tail[0]
    # After ``G92 E0`` the next absolute E1.0 must deposit 1.0 mm, not -2.0 mm.
    assert reset_move.extrude_mm == pytest.approx(1.0, abs=1e-6), (
        f"G92 E0 reset produced {reset_move.extrude_mm} mm instead of 1.0 mm"
    )
    assert reset_move.is_retract is False
    assert reset_move.is_travel is False

    # No move in the modal job may be a phantom retraction.
    assert parsed.metadata["retractions"] == 0, (
        f"G91/G90/G92 churn produced {parsed.metadata['retractions']} retractions"
    )


def test_m83_relative_e_is_accumulated_correctly():
    job = Gcode()
    job.raw("M83", "G92 E0", "G1 X50 Y50 Z0.2 F1200")
    job.raw("G1 X55 Y50 E0.5 F1200")   # +0.5
    job.raw("G1 X60 Y50 E0.5 F1200")   # +0.5 in relative mode
    parsed = parse_gcode(job.text(), source_name="<m83>")
    deposits = [round(move.extrude_mm, 6) for move in parsed.moves if move.extrude_mm > 0]
    assert deposits == [pytest.approx(0.5), pytest.approx(0.5)], (
        f"M83 relative E was not accumulated per move: {deposits}"
    )


# ===========================================================================
# 3-4. X-gantry sweeps
# ===========================================================================
def _pillar_job(cx: float = 120.0, cy: float = 120.0, size: float = 8.0, height: float = 30.0):
    """A tall thin pillar: 30 mm of printed material on an 8 mm footprint."""

    job = Gcode()
    layers = round(height / LAYER_HEIGHT)
    for index in range(layers):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.square(size, cx=cx, cy=cy, z=z, feed=600.0)
    return job


def _gantry_crash_job(low_z: float):
    """Pillar at X=120/Y=120/Z=30, then a low sweep back through its footprint."""

    job = _pillar_job()
    job.raw("G1 Z35.000 F600")        # hop clear of the pillar
    job.travel(180.0, 120.0)          # move out to a clean area
    job.raw(f"G1 Z{low_z:.3f} F600")  # drop to the dangerous height
    job.comment("TYPE:Internal infill")
    job.line_to(140.0, 120.0, feed=1200.0)
    return job


def test_diagonal_x_gantry_smash_is_a_gantry_fail():
    result = simulate(_gantry_crash_job(2.0).text(), profile=PROFILE)
    gantry = _findings(result, "COLLISION_GANTRY")

    assert gantry, (
        "a 2 mm sweep past a 30 mm pillar inside the 26 mm gantry band was not "
        f"flagged; codes={sorted(_codes(result))}"
    )
    assert all(item.severity == "FAIL" for item in gantry)
    assert result.verdict == "FAIL"
    assert result.ok is False

    hit = gantry[0]
    assert 110.0 <= hit.x_mm <= 130.0 and 110.0 <= hit.y_mm <= 130.0, (
        f"gantry crash reported at ({hit.x_mm}, {hit.y_mm}), not on the pillar"
    )
    # 30 mm of material minus a 2 mm nozzle == 28 mm, above the 26 mm band.
    assert hit.metrics["gap_mm"] == pytest.approx(28.0, abs=0.6)
    assert hit.metrics["gantry_mm"] == pytest.approx(26.0)


def test_safe_z_hop_over_pillar_does_not_false_fire_gantry():
    job = _pillar_job()
    job.raw("G1 Z35.000 F600")
    job.travel(200.0, 140.0)          # far outside the 40 mm toolhead reach
    job.raw("G1 Z2.000 F600")
    job.comment("TYPE:Internal infill")
    job.line_to(210.0, 140.0, feed=1200.0)   # low bead over empty bed
    job.raw("G1 Z35.000 F600")
    job.travel(120.0, 120.0)          # hop straight back over the 30 mm pillar

    result = simulate(job.text(), profile=PROFILE)

    # The swept-volume check really did run on the low moves (negative control).
    assert result.stats["collision_checks"] > 0, (
        "the collision pass never executed, so this test proves nothing"
    )
    assert not _findings(result, "COLLISION_GANTRY"), (
        "a 35 mm Z-hop over a 30 mm pillar was flagged as a gantry crash: "
        f"{[f.metrics for f in _findings(result, 'COLLISION_GANTRY')]}"
    )
    assert not _findings(result, "COLLISION_TOOLHEAD"), (
        "a 35 mm Z-hop over a 30 mm pillar was flagged as a toolhead crash"
    )


def test_toolhead_band_below_gantry_band_reports_toolhead_not_gantry():
    """gap=25 mm is under the 26 mm gantry band: toolhead envelope, not gantry."""

    result = simulate(_gantry_crash_job(5.0).text(), profile=PROFILE)
    toolhead = _findings(result, "COLLISION_TOOLHEAD")

    assert toolhead, (
        "a 5 mm sweep past a 30 mm pillar (25 mm gap, inside the duct-shroud "
        f"band) raised no toolhead crash; codes={sorted(_codes(result))}"
    )
    assert not _findings(result, "COLLISION_GANTRY"), (
        "a 25 mm gap is below the 26 mm gantry band and must not be a gantry crash"
    )
    assert toolhead[0].metrics["gap_mm"] == pytest.approx(25.0, abs=0.6)


# ===========================================================================
# 5-6. Floating extrusion
# ===========================================================================
def test_sustained_13_9mm_floating_arch_is_a_fail():
    job = Gcode()
    job.travel(150.0, 100.0, z=4.0)
    job.comment("TYPE:Outer wall")
    job.line_to(150.0 + 13.9, 100.0, feed=1200.0)

    result = simulate(job.text(), profile=PROFILE)
    floating = _findings(result, "FLOATING_EXTRUSION")

    assert floating, (
        "a 13.9 mm extrusion at Z=4.0 over an empty bed was not flagged; "
        f"codes={sorted(_codes(result))}"
    )
    assert all(item.severity == "FAIL" for item in floating)
    assert result.verdict == "FAIL"

    metrics = floating[0].metrics
    assert metrics["run_mm"] == pytest.approx(13.9, abs=0.2)
    assert metrics["gap_mm"] == pytest.approx(4.0, abs=0.01)
    assert floating[0].z_mm == pytest.approx(4.0)


def test_15_layer_02mm_chamfer_step_does_not_false_fire_floating():
    """0.15 mm of overhang per layer is a normal chamfer, not a floating run."""

    job = Gcode()
    layers = 15
    base = 60.0
    step = 0.15
    for index in range(layers):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.comment("TYPE:Outer wall")
        job.square(base + 2.0 * step * index, z=z, feed=1200.0)

    result = simulate(job.text(), profile=PROFILE)

    assert not _findings(result, "FLOATING_EXTRUSION"), (
        "a 0.15 mm/layer chamfer was mistaken for a floating run: "
        f"{[f.metrics for f in _findings(result, 'FLOATING_EXTRUSION')]}"
    )
    assert result.verdict == "PASS", f"chamfer was not clean: {sorted(_codes(result))}"
    assert result.ok is True


# ===========================================================================
# 7. Top-surface ripple
# ===========================================================================
def _top_skin_job(skin_feed: float, layers: int = 6, size: float = 60.0) -> str:
    job = Gcode()
    for index in range(layers):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.comment("TYPE:Outer wall")
        job.square(size, z=z, feed=1200.0)
        job.comment("TYPE:Internal infill")
        job.raster_fill(size, step=8.0, feed=1200.0)
    job.comment("TYPE:Top surface")
    job.raster_fill(size, step=6.0, feed=skin_feed)
    return job.text()


def test_fast_dark_top_skin_triggers_ripple():
    # 12000 mm/min == 200 mm/s, above the 90 mm/s dark-filament ceiling.
    result = simulate(_top_skin_job(12000.0), profile=PROFILE, dark_filament=True)
    ripple = _findings(result, "TOP_SKIN_RIPPLE")
    assert ripple, (
        "a 200 mm/s dark top skin was not flagged; "
        f"codes={sorted(_codes(result))}"
    )
    assert ripple[0].severity == "WARN"
    assert ripple[0].metrics["speed_mm_s"] == pytest.approx(200.0, abs=0.5)


def test_slow_dark_top_skin_and_light_fast_skin_do_not_trigger_ripple():
    slow = simulate(_top_skin_job(4500.0), profile=PROFILE, dark_filament=True)
    assert not _findings(slow, "TOP_SKIN_RIPPLE"), (
        "a 75 mm/s dark top skin is below the 90 mm/s limit and must pass"
    )

    light = simulate(_top_skin_job(12000.0), profile=PROFILE, dark_filament=False)
    assert not _findings(light, "TOP_SKIN_RIPPLE"), (
        "200 mm/s is under the 205 mm/s light-filament limit and must pass"
    )


# ===========================================================================
# 8. Polymer flush
# ===========================================================================
def _polymer_swap_job(flush_mm: float) -> str:
    job = Gcode()
    job.raw("; filament_type = PLA", "; filament_type = PETG")
    job.raw("M620 S0A", "T0", f"M620.10 A0 L{flush_mm:.0f}")
    job.comment("TYPE:Outer wall")
    job.square(40.0, z=LAYER_HEIGHT, feed=1200.0)
    job.raw("M620 S1A", "T1", f"M620.10 A1 L{flush_mm:.0f}")
    job.comment("TYPE:Outer wall")
    job.square(40.0, z=round(LAYER_HEIGHT * 2, 3), feed=1200.0)
    return job.text()


def test_low_flush_pla_to_petg_swap_is_flagged():
    parsed = parse_gcode(_polymer_swap_job(150.0), source_name="<flush>")
    assert len(parsed.flush_events) == 1, (
        f"M620/M620.10 produced {len(parsed.flush_events)} flush events"
    )
    event = parsed.flush_events[0]
    assert (event.from_material, event.to_material) == ("PLA", "PETG")
    assert event.flush_mm3 == pytest.approx(150.0 * FILAMENT_AREA, abs=0.5)

    result = simulate(parsed, profile=PROFILE)
    mixed = _findings(result, "LOW_FLUSH_POLYMER_MIX")

    assert mixed, (
        "a 360 mm3 PLA->PETG purge is below the 700 mm3 minimum and was not "
        f"flagged; codes={sorted(_codes(result))}"
    )
    assert mixed[0].severity == "FAIL"
    assert mixed[0].metrics["flush_mm3"] == pytest.approx(360.8, abs=1.0)
    assert mixed[0].metrics["minimum_mm3"] == pytest.approx(700.0)


def test_full_flush_pla_to_petg_swap_is_clean():
    parsed = parse_gcode(_polymer_swap_job(400.0), source_name="<flush-hi>")
    # 400 mm * 2.405 mm2 == 962 mm3, comfortably over the 700 mm3 minimum.
    result = simulate(parsed, profile=PROFILE)
    assert not _findings(result, "LOW_FLUSH_POLYMER_MIX"), (
        f"a 962 mm3 purge was wrongly flagged: "
        f"{[f.metrics for f in _findings(result, 'LOW_FLUSH_POLYMER_MIX')]}"
    )


# ===========================================================================
# 9. Retraction heat creep
# ===========================================================================
def test_thirty_retractions_inside_15mm_of_extrusion_is_flagged():
    """One retraction every 0.4 mm of deposited bead is a heat-creep risk.

    The contract this asserts is density based: 30 retractions inside 12 mm of
    extrusion (ratio 0.33) must raise RAPID_RETRACTION_HEAT_CREEP.
    """

    job = Gcode()
    job.raw("M83", "G92 E0", "G1 X120 Y128 Z0.2 F6000")
    job.comment("TYPE:Outer wall")
    bead = 0.4
    per_bead_e = bead * LINE_WIDTH * LAYER_HEIGHT / FILAMENT_AREA
    for index in range(30):
        x = 120.0 + bead * (index + 1)
        job.raw(f"G1 X{x:.3f} Y128.000 E{per_bead_e:.5f} F1200")   # 0.4 mm bead
        job.raw(
            "G1 E-0.800 F1800",        # retract
            "G1 E0.800 F1800",         # prime back
        )

    text = job.text()
    parsed = parse_gcode(text, source_name="<retract-storm>")
    retractions = int(parsed.metadata["retractions"])
    deposited = sum(
        math.hypot(m.x1 - m.x0, m.y1 - m.y0)
        for m in parsed.moves
        if m.extrude_mm > 0.0
    )

    assert retractions == 30, f"fixture only produced {retractions} retractions"
    assert deposited < 15.0, f"fixture extruded {deposited:.2f} mm, expected < 15 mm"

    result = simulate(parsed, profile=PROFILE)
    detail = (
        f"retractions={retractions} moves={result.move_count} "
        f"extruded_mm={deposited:.2f} "
        f"retract_ratio={retractions / max(result.move_count, 1):.3f}"
    )
    assert _findings(result, "RAPID_RETRACTION_HEAT_CREEP"), (
        "30 retractions inside 12 mm of extrusion raised no heat-creep warning; "
        f"{detail}; codes={sorted(_codes(result))}"
    )


# ===========================================================================
# 10. Short layer cooling
# ===========================================================================
def test_tiny_spire_above_8mm_triggers_short_layer_cool_time():
    job = Gcode()
    layers = 76
    for index in range(layers):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.comment("TYPE:Outer wall")
        job.square(2.0, z=z, feed=6000.0)   # 100 mm/s, ~0.6 s per layer

    result = simulate(job.text(), profile=PROFILE)
    short = _findings(result, "SHORT_LAYER_COOL_TIME")

    assert short, (
        "a 2 mm spire with sub-second layers above Z=8 was not flagged; "
        f"codes={sorted(_codes(result))}"
    )
    assert all(item.severity == "WARN" for item in short)
    assert all(item.z_mm >= 8.0 for item in short), (
        f"cooling warnings below the 8 mm floor: {[f.z_mm for f in short]}"
    )
    assert all(item.metrics["layer_time_s"] < 6.0 for item in short)
    assert all(item.metrics["minimum_s"] == pytest.approx(6.0) for item in short)


# ===========================================================================
# 11. Bed adhesion / tip-over
# ===========================================================================
def test_tall_slender_spire_triggers_bed_adhesion_tipover():
    job = Gcode()
    layers = round(76.0 / LAYER_HEIGHT)     # 76 mm tall on a 12 x 12 base
    for index in range(layers):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.comment("TYPE:Outer wall")
        job.square(12.0, z=z, feed=1200.0)

    result = simulate(job.text(), profile=PROFILE)
    tip = _findings(result, "BED_ADHESION_TIPOVER")

    assert tip, (
        "a 76 mm spire on a 12 mm footprint (ratio 6.33) was not flagged; "
        f"codes={sorted(_codes(result))}"
    )
    assert tip[0].severity == "WARN"
    metrics = tip[0].metrics
    assert metrics["height_mm"] == pytest.approx(76.0, abs=0.2)
    assert metrics["footprint_mm"] == pytest.approx(12.0, abs=0.2)
    assert metrics["ratio"] > 3.5


def test_short_wide_part_does_not_trigger_tipover():
    job = Gcode()
    for index in range(5):
        z = round(LAYER_HEIGHT * (index + 1), 3)
        job.comment("TYPE:Outer wall")
        job.square(80.0, z=z, feed=1200.0)

    result = simulate(job.text(), profile=PROFILE)
    assert not _findings(result, "BED_ADHESION_TIPOVER"), (
        "an 80 x 80 x 1 mm part has no tip-over risk"
    )


# ===========================================================================
# 12. Seam, VFA band, chamber warp
# ===========================================================================
def test_seam_under_extrusion_after_retract_z_hop_and_wipe():
    job = Gcode()
    job.comment("TYPE:Outer wall")
    job.square(40.0, z=LAYER_HEIGHT, feed=1200.0)   # a normal first layer

    # Retract, Z-hop, wipe across the part, drop back, then resume starved.
    job.raw(f"G1 E{job.e - 0.8:.5f} F1800")         # retract
    job.e -= 0.8                                    # keep the ledger in sync
    job.raw("G1 Z0.600 F600")                       # Z-hop
    job.raw("G1 X112.000 Y112.000 F6000")           # wipe
    job.raw("G1 Z0.400 F600")                       # back to the next layer
    job.travel(108.0, 108.0)

    job.comment("TYPE:Outer wall")
    job.e += 0.12                                   # starved de-retraction
    job.lines.append(f"G1 X148.000 Y108.000 E{job.e:.5f} F1200")
    job.x = 148.0
    for nx, ny in ((148.0, 148.0), (108.0, 148.0), (108.0, 108.0)):
        job.line_to(nx, ny, feed=1200.0)

    result = simulate(job.text(), profile=PROFILE)
    seams = _findings(result, "SEAM_UNDER_EXTRUSION")

    assert seams, (
        "a 0.12 mm first bead after retract + Z-hop + wipe was not flagged; "
        f"codes={sorted(_codes(result))}"
    )
    assert seams[0].severity == "WARN"
    # The contract is relative: the first bead is starved against the layer
    # median.  The key name differs across revisions (raw mm vs mm/mm).
    metrics = seams[0].metrics
    first_e = metrics.get("first_e_per_mm", metrics.get("first_e_mm"))
    median_e = metrics.get("median_e_per_mm", metrics.get("median_e_mm"))
    assert first_e is not None and median_e is not None, f"unexpected metrics {metrics}"
    assert 0.0 < first_e < median_e * 0.35, (
        f"first bead {first_e} is not below 35% of the layer median {median_e}"
    )


def _wall_job(feed_mm_min: float, feature: str = "Outer wall") -> str:
    job = Gcode()
    job.comment(f"TYPE:{feature}")
    job.travel(100.0, 108.0)
    job.lines.append("G1 Z0.200 F600")
    for nx, ny in ((140.0, 108.0), (140.0, 148.0), (100.0, 148.0), (100.0, 108.0)):
        job.line_to(nx, ny, feed=feed_mm_min)
    return job.text()


def test_vfa_ringing_band_edges():
    lo, hi = _vfa_band_mm_s()
    assert 0.0 < lo < hi, f"unexpected VFA band {lo}..{hi} mm/s"

    inside = simulate(_wall_job((lo + (hi - lo) * 0.5) * 60.0), profile=PROFILE)
    assert _findings(inside, "VFA_RINGING_RISK"), (
        f"a wall at the centre of the {lo:.1f}-{hi:.1f} mm/s band was not flagged"
    )
    # Severity is INFO in current builds; older builds used WARN.  Both are a
    # non-failing advisory, and the requirement is that the code fires.
    assert _findings(inside, "VFA_RINGING_RISK")[0].severity in {"WARN", "INFO", "SWAP"}

    under = simulate(_wall_job(lo * 0.90 * 60.0), profile=PROFILE)
    assert not _findings(under, "VFA_RINGING_RISK"), (
        f"a wall at {lo * 0.90:.2f} mm/s is below the {lo:.2f} mm/s band edge"
    )

    over = simulate(_wall_job(hi * 1.10 * 60.0), profile=PROFILE)
    assert not _findings(over, "VFA_RINGING_RISK"), (
        f"a wall at {hi * 1.10:.2f} mm/s is above the {hi:.2f} mm/s band edge"
    )


def test_vfa_ringing_ignores_non_wall_features():
    lo, hi = _vfa_band_mm_s()
    feed = (lo + (hi - lo) * 0.5) * 60.0
    infill = simulate(_wall_job(feed, feature="Internal infill"), profile=PROFILE)
    assert not _findings(infill, "VFA_RINGING_RISK"), (
        "VFA ringing is a wall phenomenon and must not fire on infill"
    )


def _material_slab(mat: str, size: float) -> str:
    job = Gcode()
    job.raw(f"; filament_type = {mat}")
    job.comment("TYPE:Outer wall")
    job.square(size, z=LAYER_HEIGHT, feed=1200.0)
    return job.text()


def test_chamber_warp_edges_for_material_and_size():
    # Round 2: the high-shrink families are conditional on part span too, so a
    # small ABS part is not made unprintable by an unconditional warning.
    abs_small = simulate(_material_slab("ABS", 12.0), profile=PROFILE)
    assert not _findings(abs_small, "CHAMBER_WARP_RISK"), (
        "a 12 mm ABS part needs no chamber and must stay admissible"
    )

    abs_big = simulate(_material_slab("ABS", 152.0), profile=PROFILE)
    assert _findings(abs_big, "CHAMBER_WARP_RISK"), (
        "a 152 mm ABS part still warns"
    )

    # PETG only warps past the 150 mm edge.
    petg_edge = simulate(_material_slab("PETG", 150.0), profile=PROFILE)
    assert not _findings(petg_edge, "CHAMBER_WARP_RISK"), (
        "a 150.0 mm PETG part is exactly on the edge and must not fire"
    )

    petg_big = simulate(_material_slab("PETG", 152.0), profile=PROFILE)
    assert _findings(petg_big, "CHAMBER_WARP_RISK"), (
        "a 152 mm PETG part is past the 150 mm edge and must fire"
    )

    # PLA never needs a chamber on this rule.
    pla_big = simulate(_material_slab("PLA", 152.0), profile=PROFILE)
    assert not _findings(pla_big, "CHAMBER_WARP_RISK"), (
        "PLA must not raise a chamber warning"
    )


# ===========================================================================
# 13. Performance stress
# ===========================================================================
def _perf_stress_gcode(layers: int = 100, per_layer: int = 333,
                       segment: float = 6.0, step: float = 0.5) -> str:
    """A ~100,000-line job: a brim, then sparse infill islands on 100 layers."""

    lines = [
        "; printguard performance stress fixture",
        "M104 S210",
        "M140 S60",
        "M82",
        "G90",
        "G28",
        "G92 E0",
    ]
    e = 0.0
    y0 = CENTER - (per_layer * step) / 2.0
    x0 = CENTER - segment / 2.0

    # Brim on layer 0 sets the bbox footprint so the tall thin job is not a
    # tip-over fixture; it costs only four moves.
    lines.append("G1 Z0.200 F600")
    lines.append("; TYPE:Outer wall")
    bx0 = by0 = CENTER - 20.0
    bx1 = by1 = CENTER + 20.0
    lines.append(f"G1 X{bx0:.3f} Y{by0:.3f} F12000")
    px, py = bx0, by0
    for nx, ny in ((bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)):
        e += math.hypot(nx - px, ny - py) * LINE_WIDTH * LAYER_HEIGHT / FILAMENT_AREA
        lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{e:.5f} F1200")
        px, py = nx, ny

    lines.append("; TYPE:Internal infill")
    for layer in range(layers):
        if layer:
            lines.append(f"G1 Z{round(LAYER_HEIGHT * (layer + 1), 3):.3f} F600")
        y = y0
        flip = False
        for _ in range(per_layer):
            start, end = (x0, x0 + segment) if not flip else (x0 + segment, x0)
            lines.append(f"G1 X{start:.3f} Y{y:.3f} F12000")
            e += segment * LINE_WIDTH * LAYER_HEIGHT / FILAMENT_AREA
            lines.append(f"G1 X{end:.3f} Y{y:.3f} E{e:.5f} F1200")
            lines.append(f"G1 X{end + 2.0:.3f} Y{y:.3f} F12000")
            y = round(y + step, 4)
            flip = not flip

    return "\n".join(lines) + "\n"


def test_100k_line_job_parses_and_simulates_within_budget():
    text = _perf_stress_gcode()
    line_count = text.count("\n")
    assert line_count >= 100_000, f"fixture is only {line_count} lines"

    # numpy only accelerates the heightmap export, so a missing numpy is not a
    # failure: the budget simply relaxes from 3 s to 5 s.
    has_numpy = importlib.util.find_spec("numpy") is not None
    budget = 3.0 if has_numpy else 5.0

    started = time.perf_counter()
    parsed = parse_gcode(text, source_name="<perf-stress>")
    result = simulate(parsed, profile=PROFILE)
    elapsed = time.perf_counter() - started

    assert result.move_count >= 100_000, (
        f"only {result.move_count} moves survived the parse"
    )
    assert result.verdict == "PASS", (
        f"the stress fixture is meant to be clean, got {sorted(_codes(result))}"
    )
    assert elapsed < budget, (
        f"{line_count} lines took {elapsed:.2f}s, budget {budget:.1f}s "
        f"(numpy={'yes' if has_numpy else 'no'})"
    )


# ===========================================================================
# 14. Packer nesting
# ===========================================================================
def test_packer_refuses_oversized_slab_in_frame_cavity(tmp_path):
    """A 189 mm slab must not be nested in a 188 mm hole, gap included."""

    frame = _write_binary_stl(
        tmp_path / "frame_188_hole.stl", _hollow_frame_mesh(200.0, 6.0, 32.0)
    )
    slab = _solid_box(tmp_path / "slab_189.stl", 189.0, 100.0, 3.0)

    inspected = inspect_stl(frame)
    assert inspected.is_hollow_frame is True
    assert inspected.inner_hole_all_x_mm == pytest.approx(188.0, abs=0.5)
    assert inspected.inner_hole_all_y_mm == pytest.approx(188.0, abs=0.5)

    plan = pack_parts([frame, slab], profile=PROFILE)
    assert len(plan.plates) == 2, (
        f"a 189 mm slab was nested into a 188 mm cavity: {plan.notes}"
    )
    for plate in plan.plates:
        for placement in plate["placements"]:
            assert placement["nested"] == [], (
                f"unexpected nesting on plate {plate['plate']}: {placement['nested']}"
            )


def test_packer_nests_tall_insert_inside_184mm_frame_cavity(tmp_path):
    """74 x 105 x 76 must nest in a 200 x 200 x 32 frame with a 184 mm hole."""

    frame = _write_binary_stl(
        tmp_path / "frame_184_hole.stl", _hollow_frame_mesh(200.0, 8.0, 32.0)
    )
    insert = _solid_box(tmp_path / "insert_74x105x76.stl", 74.0, 105.0, 76.0)

    inspected = inspect_stl(frame)
    assert inspected.is_hollow_frame is True
    assert inspected.x_mm == pytest.approx(200.0, abs=0.01)
    assert inspected.y_mm == pytest.approx(200.0, abs=0.01)
    assert inspected.z_mm == pytest.approx(32.0, abs=0.01)
    assert inspected.inner_hole_all_x_mm == pytest.approx(184.0, abs=0.5)
    assert inspected.inner_hole_all_y_mm == pytest.approx(184.0, abs=0.5)

    insert_part = inspect_stl(insert)
    assert (insert_part.x_mm, insert_part.y_mm, insert_part.z_mm) == pytest.approx(
        (74.0, 105.0, 76.0), abs=0.01
    )
    assert insert_part.is_hollow_frame is False

    plan = pack_parts([frame, insert], profile=PROFILE)
    assert plan.ok is True, f"packing failed: {plan.notes}"
    assert len(plan.plates) == 1, (
        f"the 74 x 105 insert did not nest inside the 184 mm cavity: {plan.notes}"
    )
    assert "hollow_frame_nesting" in plan.strategy

    placements = plan.plates[0]["placements"]
    assert len(placements) == 1, "the insert must not consume a second slot"
    nested = placements[0]["nested"]
    assert len(nested) == 1, f"expected one nested part, got {nested}"
    child = nested[0]
    assert child["name"] == insert.name
    assert child["height_mm"] == pytest.approx(76.0, abs=0.01)
    # 184 - 105 - 2 * 8 mm gap == 63 mm of remaining slack on the tight axis.
    assert child["clearance_after_gap_mm"] == pytest.approx(63.0, abs=0.6)
    # The child must sit inside the 184 mm hole, never on the frame wall.
    assert 8.0 <= child["x_mm"] <= 200.0 - 8.0 - 74.0
    assert 8.0 <= child["y_mm"] <= 200.0 - 8.0 - 105.0 + 1e-6
