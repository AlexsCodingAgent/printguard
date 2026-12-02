"""Zero-dependency visualisation for PrintGuard.

Three artefacts are produced here, all from the standard library only:

* :func:`render_heatmap_png` - a top-down bed heatmap of printed height with
  risk markers, written as an RGBA PNG by hand (``zlib`` + ``struct``).
* :func:`render_delta_png` - a green/red height-and-risk delta between two
  simulations, pixel-aligned with the heatmap.
* :func:`render_html_inspector` - a standalone HTML5 + Canvas inspector with an
  animated nozzle mascot ("Nozzy") driven by ``SimulationResult.animation_trace``.

No third-party package is imported, no network resource is referenced, and no
machine-specific path or address is embedded.  Every user-supplied string that
reaches the HTML is escaped, and the embedded JSON payload escapes ``<`` so a
crafted file name cannot close the script element.
"""

from __future__ import annotations

import math
import re
import struct
import zlib
from pathlib import Path

from .simulator import SimulationResult, simulate
from .viewer3d import build_viewer_payload, render_3d_html_inspector

__all__ = [
    "render_heatmap_png",
    "render_delta_png",
    "render_html_inspector",
    "render_3d_html_inspector",
    "run_demo_gallery",
]

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

_BED_BG = (15, 23, 42)        # #0f172a dark slate bed
_OUTER_BG = (6, 10, 18)       # page surround
_GRID_MINOR = (51, 65, 85)
_GRID_MAJOR = (71, 85, 105)
_BED_BORDER = (51, 65, 85)
_PANEL_BG = (10, 16, 28)
_TEXT = (226, 232, 240)
_TEXT_DIM = (100, 116, 139)
_TEXT_MID = (148, 163, 184)

_RED = (248, 60, 60)
_MAGENTA = (232, 64, 196)
_AMBER = (251, 191, 36)
_GREEN = (34, 197, 94)

_VERDICT_COLOR = {
    "PASS": (52, 211, 153),
    "WARN": (251, 191, 36),
    "FAIL": (244, 63, 94),
}

#: Viridis body warming into amber at the hot end.
_RAMP = (
    (0.00, (68, 1, 84)),
    (0.22, (59, 82, 139)),
    (0.45, (33, 145, 140)),
    (0.68, (94, 201, 98)),
    (0.85, (233, 213, 60)),
    (1.00, (255, 146, 43)),
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_BED_MM = 2000.0
_MIN_PNG_DIM = 96
_MAX_PNG_DIM = 4096
_MAX_GRID_DIM = 256
_MAX_RISK_POINTS = 50000


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _field(obj, name, default=None):
    """Read ``name`` from a dataclass-like object or a plain mapping."""

    if isinstance(obj, dict):
        value = obj.get(name, None)
    else:
        value = getattr(obj, name, None)
    return default if value is None else value


def _finite(value, default=0.0):
    """Coerce ``value`` to a finite float, falling back to ``default``."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _pos_finite(value, default: float, *, max_val: float | None = None) -> float:
    """Coerce ``value`` to a strictly positive finite float with optional cap."""

    number = _finite(value, default)
    if number <= 0.0:
        number = float(default)
    if max_val is not None and number > max_val:
        number = float(max_val)
    return number


def _safe_source_name(value) -> str:
    """Strip host directory prefixes while preserving synthetic tags like ``<text>``."""

    text = str(value or "")
    if not text:
        return ""
    if "<" not in text and ">" not in text:
        if "/" in text or "\\" in text:
            tail = text.replace("\\", "/").rstrip("/")
            if "/" in tail:
                tail = tail.rsplit("/", 1)[-1]
            return tail or text
        return text
    cleaned = re.sub(r"^(?:[A-Za-z]:)?(?:[^<>]*[/\\])+", "", text)
    return cleaned or text


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _mix(a, b, t):
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _ramp(t):
    """Sample the height ramp, returning an ``(r, g, b)`` tuple."""

    t = _clamp(t, 0.0, 1.0)
    for index in range(len(_RAMP) - 1):
        lo_pos, lo_col = _RAMP[index]
        hi_pos, hi_col = _RAMP[index + 1]
        if t <= hi_pos:
            span = hi_pos - lo_pos
            return _mix(lo_col, hi_col, 0.0 if span <= 0 else (t - lo_pos) / span)
    return _RAMP[-1][1]


def _coarse_grid(grid, limit: int = _MAX_GRID_DIM):
    """Downsample a 2D heightmap grid to at most ``limit x limit`` cells."""

    if not isinstance(grid, (list, tuple)) or not grid:
        return [], 0.0
    rows = len(grid)
    first_cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if rows <= limit and first_cols <= limit:
        # Still inspect up to `limit` rows for raggedness and compute peak safely.
        cols = first_cols
        for row in grid:
            if isinstance(row, (list, tuple)) and len(row) > cols:
                cols = len(row)
        if cols == 0:
            return [], 0.0
        if cols <= limit:
            out = []
            peak = 0.0
            for row in grid:
                if not isinstance(row, (list, tuple)):
                    out.append([0.0] * cols)
                    continue
                out_row = []
                for col in range(cols):
                    val = _finite(row[col], 0.0) if col < len(row) else 0.0
                    if val > peak:
                        peak = val
                    out_row.append(val)
                out.append(out_row)
            return out, peak

    cols = first_cols
    step_probe = max(1, rows // limit)
    for r_idx in range(0, rows, step_probe):
        row = grid[r_idx]
        if isinstance(row, (list, tuple)) and len(row) > cols:
            cols = len(row)
    if cols == 0:
        return [], 0.0

    step_y = max(1, int(math.ceil(rows / float(limit))))
    step_x = max(1, int(math.ceil(cols / float(limit))))
    # Bound inner-block sampling so huge synthetic grids remain O(limit^2).
    sub_step_y = max(1, step_y // 4)
    sub_step_x = max(1, step_x // 4)
    coarse = []
    peak = 0.0
    for row in range(0, rows, step_y):
        out_row = []
        row_end = min(rows, row + step_y)
        for col in range(0, cols, step_x):
            col_end = min(cols, col + step_x)
            best = 0.0
            for sub_row in range(row, row_end, sub_step_y):
                line = grid[sub_row]
                if not isinstance(line, (list, tuple)):
                    continue
                line_len = len(line)
                for sub_col in range(col, min(line_len, col_end), sub_step_x):
                    value = _finite(line[sub_col], 0.0)
                    if value > best:
                        best = value
            out_row.append(best)
            if best > peak:
                peak = best
        coarse.append(out_row)
    return coarse, peak


def _grid_of(sim):
    """Return bounded ``(grid, max_value)`` for a simulation's printed-height map."""

    grid = _field(sim, "heightmap_grid", []) or []
    return _coarse_grid(grid, limit=_MAX_GRID_DIM)


def _sample_grid(grid, fx, fy):
    """Nearest-neighbour sample of a ``[row][col]`` grid at fractional coords."""

    rows = len(grid)
    if rows == 0:
        return 0.0
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if cols == 0:
        return 0.0
    col = int(_clamp(fx, 0.0, 0.999999) * cols)
    row = int(_clamp(fy, 0.0, 0.999999) * rows)
    try:
        return _finite(grid[row][col], 0.0)
    except (IndexError, TypeError):
        return 0.0


def _risk_kind(code, severity):
    """Classify a risk point for marker drawing."""

    code = str(code or "").upper()
    severity = str(severity or "").upper()
    if code.startswith("COLLISION") or code == "OUT_OF_BOUNDS":
        return "fail"
    if code == "FLOATING_EXTRUSION":
        return "float"
    if severity == "WARN" or code == "TIGHT_CLEARANCE":
        return "warn"
    return ""


# ---------------------------------------------------------------------------
# PNG primitives
# ---------------------------------------------------------------------------


class _Canvas:
    """A tiny RGBA framebuffer drawn to through alpha-blended primitives."""

    __slots__ = ("w", "h", "px")

    def __init__(self, width, height, fill=(0, 0, 0, 255)):
        self.w = max(1, min(_MAX_PNG_DIM, int(width)))
        self.h = max(1, min(_MAX_PNG_DIM, int(height)))
        color = bytes(
            (
                int(fill[0]) & 0xFF,
                int(fill[1]) & 0xFF,
                int(fill[2]) & 0xFF,
                255 if len(fill) < 4 else int(fill[3]) & 0xFF,
            )
        )
        self.px = [bytearray(color * self.w) for _ in range(self.h)]

    # -- pixels ---------------------------------------------------------
    def blend(self, x, y, color, alpha=255):
        if x < 0 or y < 0 or x >= self.w or y >= self.h:
            return
        alpha = int(alpha)
        if alpha <= 0:
            return
        row = self.px[y]
        i = x * 4
        r, g, b = int(color[0]), int(color[1]), int(color[2])
        if alpha >= 255:
            row[i] = r
            row[i + 1] = g
            row[i + 2] = b
            row[i + 3] = 255
            return
        inv = 255 - alpha
        row[i] = (r * alpha + row[i] * inv) // 255
        row[i + 1] = (g * alpha + row[i + 1] * inv) // 255
        row[i + 2] = (b * alpha + row[i + 2] * inv) // 255
        row[i + 3] = 255

    # -- shapes ---------------------------------------------------------
    def fill_rect(self, x0, y0, x1, y1, color, alpha=255):
        x0 = int(math.floor(x0))
        y0 = int(math.floor(y0))
        x1 = int(math.ceil(x1))
        y1 = int(math.ceil(y1))
        x0 = max(0, min(self.w, x0))
        x1 = max(0, min(self.w, x1))
        y0 = max(0, min(self.h, y0))
        y1 = max(0, min(self.h, y1))
        if x1 <= x0 or y1 <= y0:
            return
        alpha = int(alpha)
        if alpha >= 255:
            chunk = bytes(
                (int(color[0]), int(color[1]), int(color[2]), 255)
            ) * (x1 - x0)
            for y in range(y0, y1):
                self.px[y][x0 * 4 : x1 * 4] = chunk
            return
        for y in range(y0, y1):
            for x in range(x0, x1):
                self.blend(x, y, color, alpha)

    def circle(self, cx, cy, radius, color, alpha=255):
        """Anti-aliased filled disc."""

        if radius <= 0:
            return
        rr = float(radius)
        x0 = max(0, int(math.floor(cx - rr - 1)))
        x1 = min(self.w, int(math.ceil(cx + rr + 1)))
        y0 = max(0, int(math.floor(cy - rr - 1)))
        y1 = min(self.h, int(math.ceil(cy + rr + 1)))
        alpha = int(alpha)
        limit = (rr + 0.5) ** 2
        for y in range(y0, y1):
            dy = y + 0.5 - cy
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                dist_sq = dx * dx + dy * dy
                if dist_sq > limit:
                    continue
                cover = rr - math.sqrt(dist_sq) + 0.5
                self.blend(x, y, color, alpha if cover >= 1.0 else int(alpha * cover))

    def ring(self, cx, cy, radius, color, alpha=255, thickness=2.0):
        if radius <= 0:
            return
        half = max(0.5, float(thickness) / 2.0)
        x0 = max(0, int(math.floor(cx - radius - half - 1)))
        x1 = min(self.w, int(math.ceil(cx + radius + half + 1)))
        y0 = max(0, int(math.floor(cy - radius - half - 1)))
        y1 = min(self.h, int(math.ceil(cy + radius + half + 1)))
        alpha = int(alpha)
        for y in range(y0, y1):
            dy = y + 0.5 - cy
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                dist = math.hypot(dx, dy)
                cover = half - abs(dist - radius) + 0.5
                if cover <= 0:
                    continue
                self.blend(x, y, color, alpha if cover >= 1.0 else int(alpha * cover))

    def line(self, x0, y0, x1, y1, color, alpha=255, thickness=1.5):
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        steps = max(1, min(steps, 4096))
        radius = max(0.5, float(thickness) / 2.0)
        for step in range(steps + 1):
            t = step / steps
            self.circle(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, color, alpha)


def _png_bytes(canvas):
    """Encode the framebuffer as an 8-bit RGBA PNG."""

    raw = bytearray()
    for row in canvas.px:
        raw.append(0)  # filter type 0 (None)
        raw += row
    compressed = zlib.compress(bytes(raw), 9)

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", canvas.w, canvas.h, 8, 6, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def _write_png(output_path, canvas):
    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(canvas))
    return path


# ---------------------------------------------------------------------------
# 5x7 bitmap font (legend and header labels only)
# ---------------------------------------------------------------------------

_FONT_SRC = """
_ 00000 00000 00000 00000 00000 00000 00000
A 01110 10001 10001 11111 10001 10001 10001
B 11110 10001 10001 11110 10001 10001 11110
C 01110 10001 10000 10000 10000 10001 01110
D 11110 10001 10001 10001 10001 10001 11110
E 11111 10000 10000 11110 10000 10000 11111
F 11111 10000 10000 11110 10000 10000 10000
G 01110 10001 10000 10111 10001 10001 01111
H 10001 10001 10001 11111 10001 10001 10001
I 01110 00100 00100 00100 00100 00100 01110
J 00111 00010 00010 00010 00010 10010 01100
K 10001 10010 10100 11000 10100 10010 10001
L 10000 10000 10000 10000 10000 10000 11111
M 10001 11011 10101 10101 10001 10001 10001
N 10001 11001 10101 10011 10001 10001 10001
O 01110 10001 10001 10001 10001 10001 01110
P 11110 10001 10001 11110 10000 10000 10000
Q 01110 10001 10001 10001 10101 10010 01101
R 11110 10001 10001 11110 10100 10010 10001
S 01111 10000 10000 01110 00001 00001 11110
T 11111 00100 00100 00100 00100 00100 00100
U 10001 10001 10001 10001 10001 10001 01110
V 10001 10001 10001 10001 10001 01010 00100
W 10001 10001 10001 10101 10101 11011 10001
X 10001 10001 01010 00100 01010 10001 10001
Y 10001 10001 01010 00100 00100 00100 00100
Z 11111 00001 00010 00100 01000 10000 11111
0 01110 10001 10011 10101 11001 10001 01110
1 00100 01100 00100 00100 00100 00100 01110
2 01110 10001 00001 00010 00100 01000 11111
3 11111 00010 00100 00010 00001 10001 01110
4 00010 00110 01010 10010 11111 00010 00010
5 11111 10000 11110 00001 00001 10001 01110
6 00110 01000 10000 11110 10001 10001 01110
7 11111 00001 00010 00100 01000 01000 01000
8 01110 10001 10001 01110 10001 10001 01110
9 01110 10001 10001 01111 00001 00010 01100
. 00000 00000 00000 00000 00000 01100 01100
, 00000 00000 00000 00000 01100 01100 11000
- 00000 00000 00000 11111 00000 00000 00000
+ 00000 00100 00100 11111 00100 00100 00000
% 11001 11010 00010 00100 01000 01011 10011
/ 00001 00010 00010 00100 01000 01000 10000
: 00000 01100 01100 00000 01100 01100 00000
! 00100 00100 00100 00100 00100 00000 00100
? 01110 10001 00001 00010 00100 00000 00100
( 00010 00100 01000 01000 01000 00100 00010
) 01000 00100 00010 00010 00010 00100 01000
> 10000 01000 00100 00010 00100 01000 10000
< 00001 00010 00100 01000 00100 00010 00001
"""

_FONT = {}
for _line in _FONT_SRC.strip().splitlines():
    _parts = _line.split()
    if len(_parts) >= 8:
        _FONT[_parts[0]] = tuple(_parts[1:8])
_FONT[" "] = _FONT.pop("_", ("00000",) * 7)
del _line, _parts


def _text_width(text, scale):
    return max(0, len(text) * 6 * scale - scale)


def _text(canvas, x, y, text, color, scale=2, alpha=255, max_chars=None):
    """Draw a 5x7 uppercase label.  Unknown glyphs render as ``?``."""

    if max_chars is not None and len(text) > max_chars:
        text = text[: max(0, max_chars - 1)] + "."
    cursor = int(x)
    for char in str(text).upper():
        if char == "_":  # profile ids read better with a space
            char = " "
        glyph = _FONT.get(char, _FONT["?"])
        for row_index, row in enumerate(glyph):
            top = int(y) + row_index * scale
            for col_index, bit in enumerate(row):
                if bit == "1":
                    canvas.fill_rect(
                        cursor + col_index * scale,
                        top,
                        cursor + (col_index + 1) * scale,
                        top + scale,
                        color,
                        alpha,
                    )
        cursor += 6 * scale


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


class _Layout:
    __slots__ = ("x", "y", "w", "h", "scale", "legend_h")

    def __init__(self, x, y, w, h, scale, legend_h):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.scale = scale
        self.legend_h = legend_h


def _layout(width, height, bed_x, bed_y):
    bed_x = max(1e-3, float(bed_x))
    bed_y = max(1e-3, float(bed_y))
    header_h = 44.0
    legend_h = 62.0
    pad = 22.0
    avail_w = max(16.0, width - 2 * pad)
    avail_h = max(16.0, height - header_h - legend_h - 10.0)
    scale = min(avail_w / bed_x, avail_h / bed_y)
    bed_w = bed_x * scale
    bed_h = bed_y * scale
    x = (width - bed_w) / 2.0
    y = header_h + (avail_h - bed_h) / 2.0
    return _Layout(x, y, bed_w, bed_h, scale, legend_h)


def _paint_bed(canvas, lay, bed_x, bed_y):
    canvas.fill_rect(lay.x, lay.y, lay.x + lay.w, lay.y + lay.h, _BED_BG)

    max_bed = max(bed_x, bed_y)
    step_mm = 10.0 if max_bed <= 320 else 20.0
    if max_bed / step_mm > 200.0:
        step_mm = max(50.0, math.ceil((max_bed / 100.0) / 50.0) * 50.0)
    major_step = 50.0 if step_mm in (10.0, 25.0, 50.0) else step_mm * 5.0

    nx = min(200, int((bed_x - 1e-6) // step_mm))
    for i in range(1, nx + 1):
        x_mm = i * step_mm
        px = lay.x + x_mm * lay.scale
        major = abs((x_mm % major_step)) < 1e-6
        canvas.fill_rect(
            px, lay.y, px + 1, lay.y + lay.h,
            _GRID_MAJOR if major else _GRID_MINOR,
            120 if major else 62,
        )
    ny = min(200, int((bed_y - 1e-6) // step_mm))
    for i in range(1, ny + 1):
        y_mm = i * step_mm
        py = lay.y + lay.h - y_mm * lay.scale
        major = abs((y_mm % major_step)) < 1e-6
        canvas.fill_rect(
            lay.x, py, lay.x + lay.w, py + 1,
            _GRID_MAJOR if major else _GRID_MINOR,
            120 if major else 62,
        )

    canvas.fill_rect(lay.x, lay.y, lay.x + lay.w, lay.y + 1, _BED_BORDER)
    canvas.fill_rect(lay.x, lay.y + lay.h - 1, lay.x + lay.w, lay.y + lay.h, _BED_BORDER)
    canvas.fill_rect(lay.x, lay.y, lay.x + 1, lay.y + lay.h, _BED_BORDER)
    canvas.fill_rect(lay.x + lay.w - 1, lay.y, lay.x + lay.w, lay.y + lay.h, _BED_BORDER)


def _paint_heat(canvas, lay, grid, peak):
    if not grid or peak <= 0:
        return
    rows = len(grid)
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if rows == 0 or cols == 0:
        return
    cell_w = lay.w / cols
    cell_h = lay.h / rows
    for row in range(rows):
        source = grid[row]
        if not isinstance(source, (list, tuple)):
            continue
        top = lay.y + lay.h - (row + 1) * cell_h
        for col in range(cols):
            try:
                value = _finite(source[col], 0.0)
            except IndexError:  # ragged grid from a foreign producer
                continue
            if value <= 0.02:
                continue
            t = (value / peak) ** 0.62
            color = _ramp(t)
            canvas.fill_rect(
                lay.x + col * cell_w,
                top,
                lay.x + (col + 1) * cell_w + 1,
                top + cell_h + 1,
                color,
                236,
            )


def _paint_markers(canvas, lay, points):
    seen = set()
    drawn = 0
    unit = max(1.0, canvas.w / 768.0)
    for scanned, item in enumerate(points or ()):
        if scanned >= _MAX_RISK_POINTS or drawn >= 1500:
            break
        code = _field(item, "code", "")
        severity = _field(item, "severity", "")
        kind = _risk_kind(code, severity)
        if not kind:
            continue
        x_mm = _finite(_field(item, "x", _field(item, "x_mm", 0.0)), 0.0)
        y_mm = _finite(_field(item, "y", _field(item, "y_mm", 0.0)), 0.0)
        px = lay.x + x_mm * lay.scale
        py = lay.y + lay.h - y_mm * lay.scale
        # Out-of-bounds hits fall outside the bed; pin them to the border so
        # the operator still sees where the head tried to go.
        px = _clamp(px, lay.x + 8.0, lay.x + lay.w - 8.0)
        py = _clamp(py, lay.y + 8.0, lay.y + lay.h - 8.0)
        key = (int(px // 9), int(py // 9), kind)
        if key in seen:
            continue
        seen.add(key)
        drawn += 1
        if kind == "fail":
            canvas.circle(px, py, 8.0 * unit, _RED, 46)
            canvas.ring(px, py, 8.0 * unit, _RED, 235, 2.2 * unit)
            canvas.line(
                px - 5 * unit, py - 5 * unit,
                px + 5 * unit, py + 5 * unit,
                _RED, 245, 2.4 * unit,
            )
            canvas.line(
                px + 5 * unit, py - 5 * unit,
                px - 5 * unit, py + 5 * unit,
                _RED, 245, 2.4 * unit,
            )
        elif kind == "float":
            canvas.circle(px, py, 7.5 * unit, _MAGENTA, 52)
            canvas.ring(px, py, 7.5 * unit, _MAGENTA, 235, 2.2 * unit)
            canvas.line(
                px, py - 5 * unit, px, py + 5 * unit, _MAGENTA, 240, 2.2 * unit
            )
            canvas.line(
                px - 5 * unit, py, px + 5 * unit, py, _MAGENTA, 240, 2.2 * unit
            )
        else:
            canvas.circle(px, py, 7.0 * unit, _AMBER, 40)
            canvas.ring(px, py, 7.0 * unit, _AMBER, 220, 2.0 * unit)


def _paint_header(
    canvas, width, verdict, profile_id, source_name, extra="", kind="HEATMAP"
):
    verdict_s = str(verdict or "PASS").upper()[:32]
    profile_s = str(profile_id or "")[:64]
    color = _VERDICT_COLOR.get(verdict_s, _TEXT_MID)
    _text(canvas, 24, 12, "PRINTGUARD", _TEXT, 2)
    _text(
        canvas,
        24 + _text_width("PRINTGUARD", 2) + 10,
        12,
        kind,
        _TEXT_DIM,
        2,
    )
    right = "%s  %s" % (verdict_s, profile_s)
    if extra:
        right = "%s  %s" % (right, str(extra)[:48])
    right_x = max(24, width - 24 - _text_width(right, 2))
    _text(canvas, right_x, 12, right, color, 2)
    max_chars = max(8, int((width - 48) / 12))
    _text(canvas, 24, 28, str(source_name) or "(unnamed)", _TEXT_DIM, 2, max_chars=max_chars)


def _paint_legend(canvas, width, height, entries):
    top = height - 62
    canvas.fill_rect(0, top, width, height, _PANEL_BG)
    canvas.fill_rect(0, top, width, top + 1, (30, 41, 59))
    slot = width / float(len(entries))
    swatch = 22
    for index, (color, label, kind) in enumerate(entries):
        sx = slot * index + 20
        sy = top + 18
        if kind == "x":
            canvas.fill_rect(sx, sy, sx + swatch, sy + swatch, (30, 41, 59))
            canvas.ring(sx + swatch / 2, sy + swatch / 2, 7.5, color, 240, 2.0)
            canvas.line(
                sx + 4, sy + 4, sx + swatch - 4, sy + swatch - 4, color, 240, 2.0
            )
            canvas.line(
                sx + swatch - 4, sy + 4, sx + 4, sy + swatch - 4, color, 240, 2.0
            )
        else:
            canvas.fill_rect(sx, sy, sx + swatch, sy + swatch, color, 255)
            canvas.fill_rect(sx, sy, sx + swatch, sy + 1, (255, 255, 255), 28)
        _text(canvas, sx + swatch + 10, sy + 7, str(label), _TEXT_MID, 2)


def _heat_legend_entries(peak):
    return (
        (_ramp(0.05), "LOW", "swatch"),
        (_ramp(0.35), "MID", "swatch"),
        (_ramp(0.68), "HIGH", "swatch"),
        (_ramp(0.97), "PEAK", "swatch"),
        (_RED, "RISK", "x"),
    )


# ---------------------------------------------------------------------------
# PNG renderers
# ---------------------------------------------------------------------------


def render_heatmap_png(sim: SimulationResult, output_path, *, width=768, height=768):
    """Render a top-down printed-height heatmap with risk markers.

    Parameters
    ----------
    sim:
        A :class:`~printguard.simulator.SimulationResult`.
    output_path:
        Destination ``.png`` path; parent folders are created on demand.
    width, height:
        Canvas size in pixels (default 768 x 768).

    Returns
    -------
    Path
        The written file.
    """

    width = _clamp(int(_finite(width, 768)), _MIN_PNG_DIM, _MAX_PNG_DIM)
    height = _clamp(int(_finite(height, 768)), _MIN_PNG_DIM, _MAX_PNG_DIM)
    bed_x = _pos_finite(_field(sim, "bed_x_mm", 256.0), 256.0, max_val=_MAX_BED_MM)
    bed_y = _pos_finite(_field(sim, "bed_y_mm", bed_x), bed_x, max_val=_MAX_BED_MM)
    grid, peak = _grid_of(sim)

    canvas = _Canvas(width, height, _OUTER_BG)
    lay = _layout(width, height, bed_x, bed_y)
    _paint_bed(canvas, lay, bed_x, bed_y)
    _paint_heat(canvas, lay, grid, peak)
    _paint_markers(canvas, lay, _field(sim, "risk_points", []) or [])
    extra = ("MAX %.1f MM" % peak) if peak > 0 else ""
    _paint_header(
        canvas,
        width,
        _field(sim, "verdict", "PASS"),
        _field(sim, "profile_id", ""),
        _safe_source_name(_field(sim, "source_name", "")),
        extra,
    )
    _paint_legend(canvas, width, height, _heat_legend_entries(peak))
    return _write_png(output_path, canvas)


def render_delta_png(
    sim_a: SimulationResult,
    sim_b: SimulationResult,
    output_path,
    *,
    width=768,
    height=768,
):
    """Render a green/red delta map between two simulations.

    Green cells are where simulation B removed printed height or risk; red
    cells are where B added height or risk.  Cell size and canvas default match
    :func:`render_heatmap_png`, so the two images align one-to-one.
    """

    width = _clamp(int(_finite(width, 768)), _MIN_PNG_DIM, _MAX_PNG_DIM)
    height = _clamp(int(_finite(height, 768)), _MIN_PNG_DIM, _MAX_PNG_DIM)
    bed_x = _pos_finite(
        _field(sim_b, "bed_x_mm", _field(sim_a, "bed_x_mm", 256.0)),
        256.0,
        max_val=_MAX_BED_MM,
    )
    bed_y = _pos_finite(
        _field(sim_b, "bed_y_mm", _field(sim_a, "bed_y_mm", bed_x)),
        bed_x,
        max_val=_MAX_BED_MM,
    )

    grid_a, _peak_a = _grid_of(sim_a)
    grid_b, _peak_b = _grid_of(sim_b)

    canvas = _Canvas(width, height, _OUTER_BG)
    lay = _layout(width, height, bed_x, bed_y)
    _paint_bed(canvas, lay, bed_x, bed_y)

    risk_a = _risk_cells(_field(sim_a, "risk_points", []) or [])
    risk_b = _risk_cells(_field(sim_b, "risk_points", []) or [])

    rows = len(grid_b) or len(grid_a) or 1
    cols = (len(grid_b[0]) if grid_b else (len(grid_a[0]) if grid_a else 1)) or 1
    cell_w = lay.w / cols
    cell_h = lay.h / rows
    added = 0
    removed = 0

    for row in range(rows):
        top = lay.y + lay.h - (row + 1) * cell_h
        fy = (row + 0.5) / rows
        for col in range(cols):
            fx = (col + 0.5) / cols
            height_a = _sample_grid(grid_a, fx, fy)
            height_b = _sample_grid(grid_b, fx, fy)
            delta = height_b - height_a
            x_mm = fx * bed_x
            y_mm = fy * bed_y
            key = (int(x_mm / 2.0), int(y_mm / 2.0))
            risk_delta = (1 if key in risk_b else 0) - (1 if key in risk_a else 0)

            if delta < -0.02 or risk_delta < 0:
                strength = min(1.0, abs(delta) / 1.5 + (0.55 if risk_delta < 0 else 0.0))
                color = _mix((15, 23, 42), _GREEN, 0.35 + 0.65 * strength)
                alpha = 120 + int(135 * strength)
                removed += 1
            elif delta > 0.02 or risk_delta > 0:
                strength = min(1.0, delta / 1.5 + (0.55 if risk_delta > 0 else 0.0))
                color = _mix((15, 23, 42), (239, 68, 68), 0.35 + 0.65 * strength)
                alpha = 120 + int(135 * strength)
                added += 1
            else:
                continue
            canvas.fill_rect(
                lay.x + col * cell_w,
                top,
                lay.x + (col + 1) * cell_w + 1,
                top + cell_h + 1,
                color,
                alpha,
            )

    extra = "+%d -%d CELLS" % (added, removed)
    _paint_header(
        canvas,
        width,
        _field(sim_b, "verdict", "PASS"),
        _field(sim_b, "profile_id", ""),
        "%s  ->  %s"
        % (
            _safe_source_name(_field(sim_a, "source_name", "A")) or "A",
            _safe_source_name(_field(sim_b, "source_name", "B")) or "B",
        ),
        extra,
        kind="DELTA",
    )
    entries = (
        (_GREEN, "REMOVED", "swatch"),
        ((134, 239, 172), "LESS", "swatch"),
        ((51, 65, 85), "SAME", "swatch"),
        ((252, 165, 165), "MORE", "swatch"),
        ((239, 68, 68), "ADDED", "swatch"),
    )
    _paint_legend(canvas, width, height, entries)
    return _write_png(output_path, canvas)


def _risk_cells(points):
    cells = set()
    for scanned, item in enumerate(points or ()):
        if scanned >= _MAX_RISK_POINTS:
            break
        x_mm = _finite(_field(item, "x", _field(item, "x_mm", 0.0)), 0.0)
        y_mm = _finite(_field(item, "y", _field(item, "y_mm", 0.0)), 0.0)
        cells.add((int(x_mm / 2.0), int(y_mm / 2.0)))
    return cells


# ---------------------------------------------------------------------------
# Demo gallery
# ---------------------------------------------------------------------------

_DEMO_CENTER = 128.0
_DEMO_AREA = math.pi * (1.75 / 2.0) ** 2


def _demo_writer(lines):
    """Return ``(travel, extrude)`` closures that append to ``lines``."""

    state = {"x": 0.0, "y": 0.0, "e": 0.0}

    def travel(tx, ty, feed=6000):
        lines.append("G1 X%.3f Y%.3f F%d" % (tx, ty, feed))
        state["x"], state["y"] = float(tx), float(ty)

    def extrude(tx, ty, feed=1200.0):
        distance = math.hypot(tx - state["x"], ty - state["y"])
        state["e"] += distance * 0.45 * 0.2 / _DEMO_AREA
        lines.append(
            "G1 X%.3f Y%.3f E%.5f F%.0f"
            % (tx, ty, state["e"], feed)
        )
        state["x"], state["y"] = float(tx), float(ty)

    return travel, extrude


def _demo_square(travel, extrude, center_x, center_y, size):
    half = size / 2.0
    travel(center_x - half, center_y - half)
    extrude(center_x + half, center_y - half)
    extrude(center_x + half, center_y + half)
    extrude(center_x - half, center_y + half)
    extrude(center_x - half, center_y - half)


def _demo_clean_gcode(layers=14, size=72.0):
    lines = ["; printguard demo: clean tower", "M82", "G90", "G28", "G92 E0", "M104 S210"]
    travel, extrude = _demo_writer(lines)
    for index in range(layers):
        lines.append("G1 Z%.3f F600" % (0.2 * (index + 1)))
        lines.append("; TYPE:Outer wall")
        _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
        lines.append("; TYPE:Internal infill")
        extrude(_DEMO_CENTER + size / 2.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def _demo_collision_gcode(layers=100, size=52.0):
    lines = ["; printguard demo: tall tower plus low traverse", "M82", "G90", "G28", "G92 E0"]
    travel, extrude = _demo_writer(lines)
    for index in range(layers):
        lines.append("G1 Z%.3f F600" % (0.2 * (index + 1)))
        lines.append("; TYPE:Outer wall")
        _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
    lines.append("G1 Z0.200 F600")
    lines.append("; TYPE:Internal infill")
    travel(_DEMO_CENTER - 40.0, _DEMO_CENTER, feed=6000)
    extrude(_DEMO_CENTER + 40.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def _demo_out_of_bounds_gcode(size=70.0):
    lines = ["; printguard demo: out of bounds travel", "M82", "G90", "G28", "G92 E0", "M104 S210"]
    travel, extrude = _demo_writer(lines)
    lines.append("G1 Z0.200 F600")
    lines.append("; TYPE:Internal infill")
    _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
    travel(999.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def run_demo_gallery(output_dir, *, width=900, height=760):
    """Simulate three demo jobs and write a heatmap plus tracker for each.

    Returns a small summary dict.  This is what ``printguard demo`` wraps.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    scenarios = (
        ("clean_tower", _demo_clean_gcode()),
        ("tall_tower_low_traverse", _demo_collision_gcode()),
        ("out_of_bounds", _demo_out_of_bounds_gcode()),
    )

    summaries = []
    results = {}
    for name, gcode in scenarios:
        sim = simulate(gcode, profile="generic_corexy_256")
        sim.source_name = "demo_%s.gcode" % name
        results[name] = sim
        png_path = render_heatmap_png(
            sim, out / ("%s_heatmap.png" % name), width=width, height=height
        )
        html_path = render_html_inspector(
            sim, out / ("%s.html" % name), title="PrintGuard demo: %s" % name
        )
        summaries.append(
            {
                "name": name,
                "verdict": sim.verdict,
                "findings": len(sim.findings),
                "heatmap": str(png_path),
                "tracker": str(html_path),
            }
        )

    clean = results.get("clean_tower")
    worst = results.get("out_of_bounds") or results.get("tall_tower_low_traverse")
    if clean is not None and worst is not None:
        render_delta_png(
            clean, worst, out / "clean_to_risk_delta.png", width=width, height=height
        )

    return {"output_dir": str(out), "scenarios": summaries}


# ---------------------------------------------------------------------------
# HTML inspector delegation
# ---------------------------------------------------------------------------


def _build_payload(sim, title=None, source_name=None, mode="3d"):
    """Build the sanitized 3D/2D viewer payload for one simulation."""

    return build_viewer_payload(
        sim,
        title=title,
        source_name=source_name,
        mode=mode,
    )


def render_html_inspector(
    sim: SimulationResult,
    output_path,
    *,
    title: str | None = None,
    source_name: str | None = None,
    mode: str = "3d",
):
    """Write a standalone HTML5 3D WebGL + Canvas3D inspector for one simulation.

    Delegates to :func:`printguard.viewer3d.render_3d_html_inspector`, supporting
    ``mode="3d"`` (default) and ``mode="2d"`` top-down inspection.
    """

    return render_3d_html_inspector(
        sim,
        output_path,
        title=title,
        source_name=source_name,
        mode=mode,
    )
