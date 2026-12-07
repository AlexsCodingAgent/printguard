"""Deterministic demo G-code gallery and pure-stdlib renderers.

The gallery builds six small, realistic slicer jobs. Each job is dimensioned so
the physics simulator trips exactly one class of check, which makes the output
useful for a quickstart notebook, a screenshot, or an acceptance test without a
slicer or a printer:

======================  =====================================================
scenario                intended finding
======================  =====================================================
``clean_cube``          none (a clean 50 x 50 x 6 mm cube)
``floating_arch``       ``FLOATING_EXTRUSION`` (15 mm unsupported arch)
``gantry_crash``        ``COLLISION_GANTRY`` / ``COLLISION_TOOLHEAD``
``fast_dark_top_skin``  ``TOP_SKIN_RIPPLE`` (200 mm/s top skin)
``low_flush_petg``      ``LOW_FLUSH_POLYMER_MIX`` (360 mm3 PLA -> PETG swap)
``tall_tipover_spire``  ``SHORT_LAYER_COOL_TIME``, ``BED_ADHESION_TIPOVER``
======================  =====================================================

Everything here is Python standard library only. The PNG written by
:func:`render_heatmap_png` is encoded with :mod:`zlib` plus :mod:`struct`, and
the inspector written by :func:`render_tracker_html` is a standalone canvas page
with its animation trace embedded. There are no network calls, no third-party
packages, no user-specific paths, and no timestamps, so repeated runs on the
same profile are byte-identical.
"""

from __future__ import annotations

import html
import json
import math
import struct
import zlib
from pathlib import Path

from .parser import FILAMENT_AREA_MM2
from .profiles import get_profile
from .simulator import simulate

__all__ = [
    "DEMO_SCENARIOS",
    "build_demo_gcode",
    "run_demo_gallery",
    "render_heatmap_png",
    "render_tracker_html",
]

#: Every scenario id, in gallery order.
DEMO_SCENARIOS: tuple[str, ...] = (
    "clean_cube",
    "floating_arch",
    "gantry_crash",
    "fast_dark_top_skin",
    "low_flush_petg",
    "tall_tipover_spire",
)

_LAYER_HEIGHT_MM = 0.2
_LINE_WIDTH_MM = 0.45
_E_PER_MM = _LINE_WIDTH_MM * _LAYER_HEIGHT_MM / FILAMENT_AREA_MM2

#: Verdict plus the finding codes each scenario must produce.
_EXPECTED: dict[str, tuple[str, frozenset[str]]] = {
    "clean_cube": ("PASS", frozenset()),
    "floating_arch": ("FAIL", frozenset({"FLOATING_EXTRUSION"})),
    "gantry_crash": (
        "FAIL",
        frozenset({"COLLISION_GANTRY", "COLLISION_TOOLHEAD"}),
    ),
    "fast_dark_top_skin": ("WARN", frozenset({"TOP_SKIN_RIPPLE"})),
    "low_flush_petg": ("FAIL", frozenset({"LOW_FLUSH_POLYMER_MIX"})),
    "tall_tipover_spire": (
        "WARN",
        frozenset({"SHORT_LAYER_COOL_TIME", "BED_ADHESION_TIPOVER"}),
    ),
}


# ---------------------------------------------------------------------------
# G-code writer
# ---------------------------------------------------------------------------


class _Job:
    """Small G-code writer with relative (M83) or absolute (M82) extrusion."""

    def __init__(
        self,
        *,
        printer: str = "Bambu Lab P2S",
        materials: str = "PLA",
        absolute_e: bool = False,
    ) -> None:
        self.lines: list[str] = []
        self.printer = printer
        self.materials = materials
        self.absolute_e = absolute_e
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.e = 0.0
        self.feed = 1800.0
        self.layer = -1

    # -- raw emission -----------------------------------------------------

    def line(self, text: str) -> None:
        self.lines.append(text)

    def comment(self, text: str) -> None:
        self.lines.append(f"; {text}")

    def feature(self, name: str) -> None:
        self.lines.append(f"; TYPE:{name}")

    def header(self, scenario: str, total_layers: int) -> None:
        self.comment("generated_by: printguard demo")
        self.comment(f"printer_model: {self.printer}")
        self.comment(f"filament_type = {self.materials}")
        self.comment("nozzle_diameter = 0.4")
        self.comment(f"layer_height = {_LAYER_HEIGHT_MM}")
        self.comment(f"total_layer_number = {total_layers}")
        self.comment(f"printguard_demo = {scenario}")
        self.line("G21")
        self.line("G90")
        self.line("M83" if not self.absolute_e else "M82")
        self.line("M104 S215")
        self.line("M140 S60")
        self.line("G28")
        self.line("G1 Z0.200 F600")
        self.feature("Start")
        self.line("G1 X12.000 Y6.000 F6000")
        if self.absolute_e:
            self.line("G1 X12.000 Y40.000 E1.05000 F1200")
            self.line("G1 X40.000 Y40.000 E2.10000 F1200")
            self.e = 2.1
        else:
            self.line("G1 X12.000 Y40.000 E1.05000 F1200")
            self.line("G1 X40.000 Y40.000 E1.05000 F1200")
        self.line("G1 X12.000 Y6.000 F6000")
        self.x, self.y, self.z = 12.0, 6.0, 0.2

    # -- motion -----------------------------------------------------------

    def move(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        feed: float | None = None,
    ) -> None:
        parts = ["G1"]
        if x is not None:
            parts.append(f"X{x:.3f}")
            self.x = float(x)
        if y is not None:
            parts.append(f"Y{y:.3f}")
            self.y = float(y)
        if z is not None:
            parts.append(f"Z{z:.3f}")
            self.z = float(z)
        if feed is not None:
            parts.append(f"F{feed:.0f}")
            self.feed = float(feed)
        if len(parts) == 1:
            return
        self.lines.append(" ".join(parts))

    def travel(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        feed: float = 6000.0,
    ) -> None:
        self.move(x=x, y=y, z=z, feed=feed)

    def extrude_to(
        self,
        x: float,
        y: float,
        feed: float,
        *,
        width: float = _LINE_WIDTH_MM,
        height: float = _LAYER_HEIGHT_MM,
    ) -> None:
        distance = math.hypot(x - self.x, y - self.y)
        if distance <= 0.0:
            return
        delta = distance * width * height / FILAMENT_AREA_MM2
        if self.absolute_e:
            self.e += delta
            e_text = f"E{self.e:.5f}"
        else:
            e_text = f"E{delta:.5f}"
        self.lines.append(
            f"G1 X{x:.3f} Y{y:.3f} {e_text} F{feed:.0f}"
        )
        self.x, self.y = float(x), float(y)
        self.feed = float(feed)

    def layer_start(self, z: float, feature: str = "Outer wall") -> None:
        self.layer += 1
        self.lines.append("; CHANGE_LAYER")
        self.lines.append(f"; Z_HEIGHT: {z:.3f}")
        self.feature(feature)
        self.move(z=z, feed=600)

    # -- shapes -----------------------------------------------------------

    def square(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        feed: float,
    ) -> None:
        self.travel(x0, y0, feed=feed * 1.4)
        self.extrude_to(x1, y0, feed)
        self.extrude_to(x1, y1, feed)
        self.extrude_to(x0, y1, feed)
        self.extrude_to(x0, y0, feed)

    def raster(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        feed: float,
        feature: str | None = None,
        spacing: float = 0.8,
    ) -> None:
        if feature:
            self.feature(feature)
        lines = max(1, int(math.floor((y1 - y0) / spacing)) + 1)
        y = y0
        forward = True
        for index in range(lines):
            start_x, end_x = (x0, x1) if forward else (x1, x0)
            self.travel(start_x, y, feed=feed * 1.5)
            self.extrude_to(end_x, y, feed)
            forward = not forward
            if index + 1 < lines:
                y = min(y1, y + spacing)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------


def _scenario_clean_cube() -> str:
    """A 50 x 50 x 6 mm cube that passes every check."""

    job = _Job()
    layers = 30
    job.header("clean_cube", layers)
    x0, y0, x1, y1 = 103.0, 103.0, 153.0, 153.0
    for index in range(layers):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(x0, y0, x1, y1, 4800.0)
        job.square(x0 + 0.45, y0 + 0.45, x1 - 0.45, y1 - 0.45, 4800.0)
        if index == layers - 1:
            job.raster(
                x0 + 0.9,
                y0 + 0.9,
                x1 - 0.9,
                y1 - 0.9,
                feed=4800.0,
                feature="Top surface",
                spacing=1.0,
            )
        else:
            job.raster(
                x0 + 0.9,
                y0 + 0.9,
                x1 - 0.9,
                y1 - 0.9,
                feed=6000.0,
                feature="Internal infill",
                spacing=2.0,
            )
    job.line("M104 S0")
    job.line("M140 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


def _scenario_floating_arch() -> str:
    """Two pillars joined by a 15 mm arch printed in mid-air at Z=15 mm."""

    job = _Job()
    layers = 74 + 2
    job.header("floating_arch", layers)
    ax0, ay0, ax1, ay1 = 112.5, 120.0, 128.5, 136.0
    bx0, bx1 = 143.5, 159.5
    for index in range(74):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        for loop in range(4):
            inset = 0.45 * loop
            job.square(ax0 + inset, ay0 + inset, ax1 - inset, ay1 - inset, 3600.0)
            job.square(bx0 + inset, ay0 + inset, bx1 - inset, ay1 - inset, 3600.0)
        job.raster(
            ax0 + 0.5,
            ay0 + 0.5,
            ax1 - 0.5,
            ay1 - 0.5,
            feed=3600.0,
            feature="Internal infill",
            spacing=1.0,
        )
        job.raster(
            bx0 + 0.5,
            ay0 + 0.5,
            bx1 - 0.5,
            ay1 - 0.5,
            feed=3600.0,
            feature="Internal infill",
            spacing=1.0,
        )
    for arch in range(2):
        z = round(15.0 + _LAYER_HEIGHT_MM * arch, 3)
        job.layer_start(z, "Overhang wall")
        y = ay0 + 0.5
        while y <= ay1 - 0.5:
            job.travel(ax1, y, feed=1200.0)
            job.extrude_to(bx0, y, 1200.0)
            y += 1.0
    job.line("M104 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


def _scenario_gantry_crash() -> str:
    """A hollow frame and a tall spire that the gantry hits on many layers.

    The frame is four walls with an empty interior, so it is tall but mostly
    air.  A separate eight-millimetre spire climbs to 40 mm beside it.  Once
    the spire is tall, every layer of a small second job drops the head to
    Z=1 mm and drives it across the bed, dragging the X gantry through the
    spire.  One final traverse at Z=22 mm puts the duct shroud into the same
    wall instead.  Each crash lands on its own layer, so the tracker shows a
    repeated, escalating failure rather than a single hit.
    """

    job = _Job(absolute_e=True)
    frame_layers = 100           # 20 mm of hollow frame
    spire_layers = 200           # 40 mm spire: above the 25 mm gantry band
    crash_layers = 15
    job.header("gantry_crash", spire_layers + crash_layers + 1)

    frame = (64.0, 64.0, 160.0, 160.0)
    spire = (172.0, 172.0, 180.0, 180.0)

    for index in range(spire_layers):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        if index < frame_layers:
            for loop in range(3):
                inset = _LINE_WIDTH_MM * loop
                job.square(
                    frame[0] + inset,
                    frame[1] + inset,
                    frame[2] - inset,
                    frame[3] - inset,
                    3600.0,
                )
        job.square(spire[0], spire[1], spire[2], spire[3], 3600.0)

    # Second job: one crash traverse per layer, each on its own layer index.
    block = (200.0, 20.0, 230.0, 50.0)
    for index in range(crash_layers):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(block[0], block[1], block[2], block[3], 3600.0)
        job.raster(
            block[0] + 0.5,
            block[1] + 0.5,
            block[2] - 0.5,
            block[3] - 0.5,
            feed=3600.0,
            feature="Internal infill",
            spacing=1.0,
        )
        job.feature("Travel")
        # Park in clear air, drop, then drive the gantry through the spire.
        job.travel(x=245.0, y=12.0, feed=9000.0)
        job.travel(z=1.0, feed=600.0)
        job.travel(x=40.0, y=176.0, feed=9000.0)
        job.travel(x=230.0, y=176.0, feed=9000.0)
        job.travel(x=245.0, y=12.0, feed=9000.0)

    # Final pass at Z=22 mm: the duct shroud takes this one, not the gantry.
    job.layer_start(round(_LAYER_HEIGHT_MM * (crash_layers + 1), 3), "Travel")
    job.travel(x=245.0, y=12.0, feed=9000.0)
    job.travel(z=22.0, feed=600.0)
    job.travel(x=40.0, y=176.0, feed=9000.0)
    job.travel(x=230.0, y=176.0, feed=9000.0)
    job.line("M104 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


def _scenario_fast_dark_top_skin() -> str:
    """A flat part whose top skin runs at 200 mm/s (F12000)."""

    job = _Job()
    layers = 10
    job.header("fast_dark_top_skin", layers)
    x0, y0, x1, y1 = 98.0, 98.0, 158.0, 158.0
    for index in range(layers - 1):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(x0, y0, x1, y1, 4800.0)
        job.square(x0 + 0.45, y0 + 0.45, x1 - 0.45, y1 - 0.45, 4800.0)
        job.raster(
            x0 + 0.9,
            y0 + 0.9,
            x1 - 0.9,
            y1 - 0.9,
            feed=7200.0,
            feature="Internal infill",
            spacing=2.0,
        )
    z = round(_LAYER_HEIGHT_MM * layers, 3)
    job.layer_start(z, "Outer wall")
    job.square(x0, y0, x1, y1, 4800.0)
    job.square(x0 + 0.45, y0 + 0.45, x1 - 0.45, y1 - 0.45, 4800.0)
    job.raster(
        x0 + 0.9,
        y0 + 0.9,
        x1 - 0.9,
        y1 - 0.9,
        feed=12000.0,
        feature="Top surface",
        spacing=1.0,
    )
    job.line("M104 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


def _scenario_low_flush_petg() -> str:
    """PLA to PETG swap with only 150 mm of purge (360 mm3, under 700 mm3)."""

    job = _Job(materials="PLA;PETG")
    layers = 4
    job.header("low_flush_petg", layers)
    pla = (88.0, 108.0, 128.0, 148.0)
    petg = (178.0, 108.0, 218.0, 148.0)

    for index in range(4):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(pla[0], pla[1], pla[2], pla[3], 4800.0)
        job.raster(
            pla[0] + 0.5,
            pla[1] + 0.5,
            pla[2] - 0.5,
            pla[3] - 0.5,
            feed=6000.0,
            feature="Internal infill",
            spacing=0.6,
        )

    # Filament swap: 150 mm of purge is 360 mm3, well below the 700 mm3 floor.
    job.feature("Travel")
    job.travel(z=1.0, feed=600.0)
    job.travel(x=190.0, y=100.0, feed=9000.0)
    job.line("M620.10 A0 L150")
    job.line("T1")
    job.line("M104 S240")

    for index in range(2):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(petg[0], petg[1], petg[2], petg[3], 3600.0)
        job.raster(
            petg[0] + 0.5,
            petg[1] + 0.5,
            petg[2] - 0.5,
            petg[3] - 0.5,
            feed=4800.0,
            feature="Internal infill",
            spacing=0.6,
        )
    job.line("M104 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


def _scenario_tall_tipover_spire() -> str:
    """A 12 x 12 x 76 mm spire printed fast: thin footprint, short layers."""

    job = _Job()
    layers = 380
    job.header("tall_tipover_spire", layers)
    x0, y0, x1, y1 = 122.0, 122.0, 134.0, 134.0
    for index in range(layers):
        z = round(_LAYER_HEIGHT_MM * (index + 1), 3)
        job.layer_start(z, "Outer wall")
        job.square(x0, y0, x1, y1, 9000.0)
        job.raster(
            x0 + 0.5,
            y0 + 0.5,
            x1 - 0.5,
            y1 - 0.5,
            feed=9000.0,
            feature="Internal infill",
            spacing=1.0,
        )
    job.line("M104 S0")
    job.line("G1 X10.000 Y10.000 F6000")
    job.line("M84")
    return job.text()


_BUILDERS = {
    "clean_cube": _scenario_clean_cube,
    "floating_arch": _scenario_floating_arch,
    "gantry_crash": _scenario_gantry_crash,
    "fast_dark_top_skin": _scenario_fast_dark_top_skin,
    "low_flush_petg": _scenario_low_flush_petg,
    "tall_tipover_spire": _scenario_tall_tipover_spire,
}


def build_demo_gcode(scenario: str) -> str:
    """Return a deterministic multi-layer G-code job for ``scenario``.

    Raises ``ValueError`` for an unknown scenario id.
    """

    key = str(scenario).strip().lower()
    builder = _BUILDERS.get(key)
    if builder is None:
        raise ValueError(
            f"unknown demo scenario {scenario!r}; "
            f"available: {', '.join(DEMO_SCENARIOS)}"
        )
    return builder()


# ---------------------------------------------------------------------------
# PNG heat map (standard library only)
# ---------------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_RAMP = (
    (0.00, (14, 22, 38)),
    (0.25, (18, 74, 124)),
    (0.50, (30, 148, 146)),
    (0.72, (232, 190, 80)),
    (0.88, (226, 110, 52)),
    (1.00, (214, 52, 44)),
)


def _ramp(value: float) -> tuple[int, int, int]:
    t = 0.0 if value < 0.0 else 1.0 if value > 1.0 else value
    for index in range(1, len(_RAMP)):
        left_t, left_c = _RAMP[index - 1]
        right_t, right_c = _RAMP[index]
        if t <= right_t:
            span = right_t - left_t
            fraction = 0.0 if span <= 0.0 else (t - left_t) / span
            return (
                int(round(left_c[0] + (right_c[0] - left_c[0]) * fraction)),
                int(round(left_c[1] + (right_c[1] - left_c[1]) * fraction)),
                int(round(left_c[2] + (right_c[2] - left_c[2]) * fraction)),
            )
    return _RAMP[-1][1]


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _write_png(path: Path, width: int, height: int, rows: list[bytes]) -> None:
    raw = b"".join(b"\x00" + row for row in rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    payload = (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def render_heatmap_png(simulation, output_path, *, title: str | None = None) -> str:
    """Write a PNG of the printed-height map plus the risk markers.

    ``simulation`` is a :class:`~printguard.simulator.SimulationResult`. When
    ``printguard.visualize`` is available (it is part of the standard build),
    that renderer is used so every surface shares one look; otherwise the local
    ``zlib`` encoder below keeps this module self-contained. Returns the path as
    a string.
    """

    try:  # shared renderer shipped with the package
        from .visualize import render_heatmap_png as canonical
    except (ImportError, AttributeError):
        canonical = None
    if canonical is not None:
        try:
            return str(canonical(simulation, output_path))
        except TypeError:  # pragma: no cover - older signature
            return str(canonical(simulation, str(output_path)))

    path = Path(output_path)
    grid = getattr(simulation, "heightmap_grid", None) or []
    rows_in = len(grid)
    cols_in = len(grid[0]) if rows_in else 0
    res = float(getattr(simulation, "grid_res_mm", 1.0) or 1.0)

    if rows_in < 1 or cols_in < 1:
        blank = bytes((22, 24, 30)) * 8
        _write_png(path, 8, 8, [blank for _ in range(8)])
        return str(path)

    max_height = 0.0
    for row in grid:
        for value in row:
            if value > max_height:
                max_height = float(value)
    if max_height <= 0.0:
        max_height = 1.0

    step = max(1, int(math.ceil(max(cols_in, rows_in) / 560.0)))
    width = int(math.ceil(cols_in / step))
    height = int(math.ceil(rows_in / step))

    pixels = bytearray(width * height * 3)
    for py in range(height):
        source = grid[min(rows_in - 1, py * step)]
        base = py * width * 3
        for px in range(width):
            value = float(source[min(cols_in - 1, px * step)])
            offset = base + px * 3
            if value <= 0.0:
                red, green, blue = 22, 24, 30
            else:
                red, green, blue = _ramp(value / max_height)
            pixels[offset] = red
            pixels[offset + 1] = green
            pixels[offset + 2] = blue

    for point in getattr(simulation, "risk_points", None) or []:
        try:
            mark_x = int(float(point["x"]) / res / step)
            mark_y = int(float(point["y"]) / res / step)
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= mark_x < width and 0 <= mark_y < height):
            continue
        colour = (255, 64, 48) if point.get("severity") == "FAIL" else (255, 184, 64)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                nx, ny = mark_x + dx, mark_y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    offset = (ny * width + nx) * 3
                    pixels[offset] = colour[0]
                    pixels[offset + 1] = colour[1]
                    pixels[offset + 2] = colour[2]

    rows = [
        bytes(pixels[start : start + width * 3])
        for start in range(0, width * height * 3, width * 3)
    ]
    _write_png(path, width, height, rows)
    return str(path)


# ---------------------------------------------------------------------------
# Standalone HTML tracker (Nozzy)
# ---------------------------------------------------------------------------

_TRACKER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@TITLE@@ &middot; PrintGuard Nozzy tracker</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.45 -apple-system, "Segoe UI", Roboto, sans-serif;
         background: #10131a; color: #e6e9ef; }
  header { padding: 18px 22px 6px; }
  h1 { margin: 0 0 4px; font-size: 20px; letter-spacing: .2px; }
  .meta { color: #9aa4b6; font-size: 13px; }
  .verdict { font-weight: 700; }
  .PASS { color: #49d18a; } .WARN { color: #f2c14e; } .FAIL { color: #ff5f56; }
  main { display: grid; grid-template-columns: minmax(320px, 720px) 1fr;
         gap: 18px; padding: 12px 22px 26px; align-items: start; }
  canvas { width: 100%; max-width: 720px; height: auto; border-radius: 10px;
           background: #171b24; border: 1px solid #262c3a; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 0; }
  button { appearance: none; border: 1px solid #333b4d; background: #1c2230;
           color: #e6e9ef; border-radius: 8px; padding: 7px 12px;
           font: inherit; cursor: pointer; }
  button:hover { background: #253046; }
  button.primary { background: #2b6cf6; border-color: #3c79ff; }
  input[type=range] { width: 100%; margin-top: 10px; accent-color: #2b6cf6; }
  .panel { border: 1px solid #262c3a; border-radius: 10px; padding: 12px 14px;
           background: #151922; }
  .panel h2 { margin: 0 0 8px; font-size: 13px; text-transform: uppercase;
              letter-spacing: .08em; color: #8f9ab0; }
  ul { margin: 0; padding-left: 18px; }
  li { margin: 4px 0; }
  code { color: #9ad0ff; }
  .hint { color: #8f9ab0; font-size: 12px; margin-top: 8px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>Nozzy &middot; PrintGuard crash cinema</h1>
  <div class="meta">@@TITLE@@ &middot; profile <code>@@PROFILE@@</code> &middot;
    <span class="verdict @@VERDICT@@">@@VERDICT@@</span> &middot;
    @@LAYERS@@ layers &middot; @@MOVES@@ moves &middot;
    @@FINDINGS@@ finding(s)</div>
</header>
<main>
  <section>
    <canvas id="bed" width="720" height="720" aria-label="Bed animation"></canvas>
    <div class="controls">
      <button id="play" class="primary">Pause</button>
      <button id="crash">Jump to Next Crash</button>
      <button id="crazy">GO CRAZY</button>
      <button id="reset">Reset</button>
    </div>
    <input id="seek" type="range" min="0" max="100" value="0" step="1">
    <div class="hint" id="status"></div>
  </section>
  <aside class="panel">
    <h2>Findings</h2>
    <ul id="findings"></ul>
    <div class="hint">A red marker is a FAIL, amber is a WARN. The trace is
      embedded in this file, so it opens offline.</div>
  </aside>
</main>
<script id="pg-data" type="application/json">@@DATA@@</script>
<script>
(function () {
  "use strict";
  var data = JSON.parse(document.getElementById("pg-data").textContent);
  var canvas = document.getElementById("bed");
  var ctx = canvas.getContext("2d");
  var W = canvas.width, H = canvas.height;
  var bedX = data.bed[0] || 256, bedY = data.bed[1] || 256;
  var frames = data.frames || [];
  var risk = data.risk || [];
  var index = 0, playing = true, speed = 1, last = 0, accumulator = 0;

  function px(x) { return (x / bedX) * W; }
  function py(y) { return H - (y / bedY) * H; }

  var ramp = data.ramp || [[0,[14,22,38]],[0.5,[30,148,146]],[1,[214,52,44]]];
  function colour(t) {
    t = Math.max(0, Math.min(1, t));
    for (var i = 1; i < ramp.length; i++) {
      if (t <= ramp[i][0]) {
        var a = ramp[i - 1], b = ramp[i];
        var span = (b[0] - a[0]) || 1;
        var f = (t - a[0]) / span;
        return "rgb(" + Math.round(a[1][0] + (b[1][0] - a[1][0]) * f) + ","
          + Math.round(a[1][1] + (b[1][1] - a[1][1]) * f) + ","
          + Math.round(a[1][2] + (b[1][2] - a[1][2]) * f) + ")";
      }
    }
    var top = ramp[ramp.length - 1];
    return "rgb(" + top[1][0] + "," + top[1][1] + "," + top[1][2] + ")";
  }

  function drawBed() {
    ctx.fillStyle = "#171b24";
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "#232a38";
    ctx.lineWidth = 1;
    for (var i = 1; i < 8; i++) {
      ctx.beginPath();
      ctx.moveTo(W * i / 8, 0); ctx.lineTo(W * i / 8, H); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, H * i / 8); ctx.lineTo(W, H * i / 8); ctx.stroke();
    }
    ctx.strokeStyle = "#3a4459";
    ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
  }

  function maxZ() { return data.max_z > 0 ? data.max_z : 1; }

  function draw() {
    drawBed();
    for (var i = 0; i <= index && i < frames.length; i++) {
      var f = frames[i];
      var flagged = f.sev === "FAIL" || f.sev === "WARN";
      ctx.strokeStyle = flagged
        ? (f.sev === "FAIL" ? "#ff5f56" : "#f2c14e")
        : colour((f.z1 || 0) / maxZ());
      ctx.lineWidth = flagged ? 2.4 : 1;
      ctx.beginPath();
      ctx.moveTo(px(f.x0), py(f.y0));
      ctx.lineTo(px(f.x1), py(f.y1));
      ctx.stroke();
    }
    for (var r = 0; r < risk.length; r++) {
      var point = risk[r];
      ctx.fillStyle = point.severity === "FAIL" ? "#ff5f56" : "#ffb840";
      ctx.fillRect(px(point.x) - 2, py(point.y) - 2, 4, 4);
    }
    if (frames.length) {
      var head = frames[Math.min(index, frames.length - 1)];
      ctx.fillStyle = "#7dd3fc";
      ctx.beginPath();
      ctx.arc(px(head.x1), py(head.y1), 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    var seek = document.getElementById("seek");
    if (seek.max !== String(Math.max(0, frames.length - 1))) {
      seek.max = String(Math.max(0, frames.length - 1));
    }
    seek.value = String(index);
    var current = frames[index];
    document.getElementById("status").textContent = frames.length
      ? ("frame " + index + " / " + (frames.length - 1)
         + " | layer " + current.l + " | z " + current.z1.toFixed(2) + " mm"
         + " | speed " + current.spd.toFixed(0) + " mm/s")
      : "no animation frames";
  }

  function nextCrash() {
    for (var i = index + 1; i < frames.length; i++) {
      if (frames[i].sev === "FAIL" || frames[i].sev === "WARN") {
        index = i;
        draw();
        return;
      }
    }
    document.getElementById("status").textContent = "no further crash in this trace";
  }

  function tick(now) {
    if (!last) { last = now; }
    var delta = now - last;
    last = now;
    if (playing && frames.length) {
      accumulator += delta * speed;
      var advance = Math.floor(accumulator / 16);
      if (advance > 0) {
        accumulator -= advance * 16;
        index += advance;
        if (index >= frames.length - 1) { index = frames.length - 1; playing = false; }
        draw();
      }
    }
    window.requestAnimationFrame(tick);
  }

  document.getElementById("play").addEventListener("click", function () {
    playing = !playing;
    if (playing && index >= frames.length - 1) { index = 0; }
    this.textContent = playing ? "Pause" : "Play";
  });
  document.getElementById("crash").addEventListener("click", function () {
    playing = false;
    document.getElementById("play").textContent = "Play";
    nextCrash();
  });
  document.getElementById("crazy").addEventListener("click", function () {
    speed = 12;
    playing = true;
    if (index >= frames.length - 1) { index = 0; }
    document.getElementById("play").textContent = "Pause";
  });
  document.getElementById("reset").addEventListener("click", function () {
    index = 0; speed = 1; playing = true; accumulator = 0;
    document.getElementById("play").textContent = "Pause";
    draw();
  });
  document.getElementById("seek").addEventListener("input", function () {
    index = parseInt(this.value, 10) || 0;
    playing = false;
    document.getElementById("play").textContent = "Play";
    draw();
  });

  var list = document.getElementById("findings");
  var findings = data.findings || [];
  if (!findings.length) {
    var none = document.createElement("li");
    none.textContent = "No findings. This job passes every check.";
    list.appendChild(none);
  }
  findings.forEach(function (finding) {
    var item = document.createElement("li");
    var sev = document.createElement("strong");
    sev.textContent = finding.severity + " ";
    sev.className = finding.severity;
    item.appendChild(sev);
    item.appendChild(document.createTextNode(finding.code));
    if (finding.layer !== null && finding.layer !== undefined) {
      item.appendChild(document.createTextNode(" (layer " + finding.layer + ")"));
    }
    var message = document.createElement("div");
    message.className = "hint";
    message.textContent = finding.message;
    item.appendChild(message);
    list.appendChild(item);
  });

  draw();
  window.requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def render_tracker_html(simulation, output_path, *, title: str | None = None) -> str:
    """Write a standalone Nozzy canvas tracker for ``simulation``.

    Prefers the shared ``printguard.visualize`` inspector when it is importable
    so every surface renders the same page; otherwise the local template below
    embeds the animation trace, risk points and findings as JSON. Either way the
    page works offline, with no CDN and no network calls, and script-closing
    sequences are escaped so a hostile ``source_name`` stays inert. Returns the
    path as a string.
    """

    try:  # shared inspector shipped with the package
        from .visualize import render_html_inspector as canonical
    except (ImportError, AttributeError):
        canonical = None
    if canonical is not None:
        try:
            return str(canonical(simulation, output_path, title=title))
        except TypeError:  # pragma: no cover - older signature
            return str(canonical(simulation, str(output_path)))

    path = Path(output_path)
    label = title or getattr(simulation, "source_name", None) or "printguard job"
    findings = [
        finding.to_dict()
        if hasattr(finding, "to_dict")
        else dict(finding)
        for finding in getattr(simulation, "findings", None) or []
    ]
    stats = getattr(simulation, "stats", None) or {}
    payload = {
        "bed": [
            float(getattr(simulation, "bed_x_mm", 256.0) or 256.0),
            float(getattr(simulation, "bed_y_mm", 256.0) or 256.0),
        ],
        "verdict": str(getattr(simulation, "verdict", "PASS")),
        "profile": str(getattr(simulation, "profile_id", "")),
        "max_z": float(stats.get("bed_max_z_mm") or stats.get("max_z_mm") or 0.0),
        "frames": list(getattr(simulation, "animation_trace", None) or []),
        "risk": list(getattr(simulation, "risk_points", None) or []),
        "findings": findings,
        "ramp": [[t, list(colour)] for t, colour in _RAMP],
    }
    blob = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    blob = blob.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    page = _TRACKER_TEMPLATE
    page = page.replace("@@TITLE@@", html.escape(str(label)))
    page = page.replace("@@PROFILE@@", html.escape(payload["profile"]))
    page = page.replace(
        "@@VERDICT@@", html.escape(payload["verdict"]).upper()
    )
    page = page.replace("@@LAYERS@@", str(_as_int(getattr(simulation, "layer_count", 0))))
    page = page.replace("@@MOVES@@", str(_as_int(getattr(simulation, "move_count", 0))))
    page = page.replace("@@FINDINGS@@", str(len(findings)))
    page = page.replace("@@DATA@@", blob)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------


def run_demo_gallery(output_dir: str | Path, *, profile: str = "bambu_p2s") -> dict:
    """Simulate every demo scenario and render its heat map and tracker.

    Returns ``{"ok", "profile", "output_dir", "scenarios"}`` where each scenario
    entry carries the verdict, finding codes, and the two rendered paths.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    profile_obj = get_profile(profile)

    scenarios: list[dict] = []
    all_matched = True
    for name in DEMO_SCENARIOS:
        gcode = build_demo_gcode(name)
        dark = name == "fast_dark_top_skin"
        result = simulate(gcode, profile=profile_obj, dark_filament=dark)
        # Name the job in the artefacts; the raw text parses as "<text>".
        result.source_name = f"{name}.gcode"

        heatmap = out / f"{name}_heatmap.png"
        tracker = out / f"{name}_tracker.html"
        render_heatmap_png(result, heatmap, title=name)
        render_tracker_html(result, tracker, title=name)

        codes = sorted({finding.code for finding in result.findings})
        expected_verdict, expected_codes = _EXPECTED[name]
        matched = (
            result.verdict == expected_verdict
            and expected_codes <= set(codes)
            and (name != "clean_cube" or not codes)
        )
        all_matched = all_matched and matched
        scenarios.append(
            {
                "scenario": name,
                "verdict": result.verdict,
                "ok": result.ok,
                "dark_filament": dark,
                "finding_count": len(result.findings),
                "findings": codes,
                "expected": sorted(expected_codes),
                "matched": matched,
                "layer_count": result.layer_count,
                "move_count": result.move_count,
                "estimated_time_s": round(result.estimated_time_s, 2),
                "heatmap": str(heatmap),
                "tracker": str(tracker),
            }
        )

    report = {
        "ok": all_matched,
        "profile": profile_obj.id,
        "profile_name": profile_obj.name,
        "output_dir": str(out),
        "scenarios": scenarios,
    }
    summary = out / "gallery.json"
    summary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
