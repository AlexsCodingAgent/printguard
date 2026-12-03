"""Fast 2.5D physics and four-zone toolhead collision simulator.

The simulator is a single streaming pass over the parsed moves.  It keeps a
printed-height map at ``grid_res_mm`` so every check can reason about what is
already on the bed:

1. Toolhead / gantry swept-volume collision (4 zones, ``COLLISION_TOOLHEAD``,
   ``COLLISION_GANTRY``, ``TIGHT_CLEARANCE``)
2. Unsupported extrusion (``FLOATING_EXTRUSION``)
3. Top-surface ripple (``TOP_SKIN_RIPPLE``)
4. Bed adhesion / corner warp (``BED_ADHESION_TIPOVER``, ``CORNER_WARP_RISK``)
5. Motion time, volumetric flow, layer cooling (``OVER_VOLUMETRIC_FLOW``,
   ``SHORT_LAYER_COOL_TIME``)
6. Purge and retraction health (``LOW_FLUSH_POLYMER_MIX``,
   ``HIGH_PURGE_RATIO``, ``RAPID_RETRACTION_HEAT_CREEP``)
7. Bed bounds (``OUT_OF_BOUNDS``)
8. Surface quality (``SEAM_UNDER_EXTRUSION``, ``VFA_RINGING_RISK``,
   ``CHAMBER_WARP_RISK``)

Pure standard library.  ``numpy`` is used only as an optional fast path when it
is already installed; every code path has a working pure-Python fallback.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

from .parser import FILAMENT_AREA_MM2, ParsedGcode, load_gcode_or_3mf
from .profiles import PrinterProfile, get_profile

try:  # optional fast path, never a requirement
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - numpy is optional
    _np = None

__all__ = [
    "Finding",
    "SimulationResult",
    "simulate",
    "CHECK_CODES",
]

#: Every finding code the simulator can emit.
CHECK_CODES = (
    "COLLISION_TOOLHEAD",
    "COLLISION_GANTRY",
    "TIGHT_CLEARANCE",
    "FLOATING_EXTRUSION",
    "TOP_SKIN_RIPPLE",
    "BED_ADHESION_TIPOVER",
    "CORNER_WARP_RISK",
    "OVER_VOLUMETRIC_FLOW",
    "SHORT_LAYER_COOL_TIME",
    "RAPID_RETRACTION_HEAT_CREEP",
    "LOW_FLUSH_POLYMER_MIX",
    "HIGH_PURGE_RATIO",
    "OUT_OF_BOUNDS",
    "SEAM_UNDER_EXTRUSION",
    "VFA_RINGING_RISK",
    "CHAMBER_WARP_RISK",
    "THIN_TALL_WALL_COLLAPSE",
    "COARSE_STAIR_STEP_TOP",
    "NO_MOVES",
)

_DEFAULT_LINE_WIDTH_MM = 0.42
_TOP_SKIN_LIMIT_MM_S = 205.0
_TOP_SKIN_LIMIT_DARK_MM_S = 90.0
_FLOAT_MIN_RUN_MM = 4.0
_FLOAT_BRIDGE_MAX_MM = 16.0
_FLOAT_MIN_GAP_MM = 0.5
_SHORT_LAYER_S = 6.0
_MIN_FLUSH_MM3 = 700.0
_TRACE_CAP = 8000
_SEVERITY_RANK = {"FAIL": 3, "WARN": 2, "SWAP": 2, "INFO": 1}

_SEV_ORDER = {"FAIL": 0, "WARN": 1, "SWAP": 1, "INFO": 2}


# ---------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    code: str
    severity: str
    layer: int
    x_mm: float | None
    y_mm: float | None
    z_mm: float | None
    message: str
    suggestion: str
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimulationResult:
    ok: bool = True
    verdict: str = "PASS"
    profile_id: str = ""
    source_name: str = ""
    elapsed_s: float = 0.0
    layer_count: int = 0
    move_count: int = 0
    estimated_time_s: float = 0.0
    min_clearance_mm: float = 0.0
    stats: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    heightmap_grid: list[list[float]] = field(default_factory=list)
    grid_res_mm: float = 1.0
    bed_x_mm: float = 0.0
    bed_y_mm: float = 0.0
    risk_points: list[dict] = field(default_factory=list)
    animation_trace: list[dict] = field(default_factory=list)

    def to_dict(self, include_grid: bool = False, include_trace: bool = False) -> dict:
        payload = {
            "ok": self.ok,
            "verdict": self.verdict,
            "profile_id": self.profile_id,
            "source_name": self.source_name,
            "elapsed_s": round(self.elapsed_s, 4),
            "layer_count": self.layer_count,
            "move_count": self.move_count,
            "estimated_time_s": round(self.estimated_time_s, 3),
            "min_clearance_mm": self.min_clearance_mm,
            "stats": self.stats,
            "findings": [finding.to_dict() for finding in self.findings],
            "grid_res_mm": self.grid_res_mm,
            "bed_x_mm": self.bed_x_mm,
            "bed_y_mm": self.bed_y_mm,
            "risk_points": self.risk_points,
        }
        if include_grid:
            payload["heightmap_grid"] = self.heightmap_grid
        if include_trace:
            payload["animation_trace"] = self.animation_trace
        return payload


# ---------------------------------------------------------------------------
# Printed-height map
# ---------------------------------------------------------------------------


class _HeightMap:
    """Printed top-surface height per cell, plus a 4 mm max-pooled mirror."""

    __slots__ = ("res", "nx", "ny", "data", "cres", "cnx", "cny", "coarse")

    def __init__(self, bed_x_mm: float, bed_y_mm: float, res: float, coarse_res: float = 4.0):
        self.res = float(res)
        self.nx = max(1, int(math.ceil(bed_x_mm / self.res)))
        self.ny = max(1, int(math.ceil(bed_y_mm / self.res)))
        self.data = [0.0] * (self.nx * self.ny)
        self.cres = float(coarse_res)
        self.cnx = max(1, int(math.ceil(bed_x_mm / self.cres)))
        self.cny = max(1, int(math.ceil(bed_y_mm / self.cres)))
        self.coarse = [0.0] * (self.cnx * self.cny)

    def get_xy(self, x: float, y: float) -> float:
        ix = int(x / self.res)
        iy = int(y / self.res)
        if ix < 0:
            ix = 0
        elif ix >= self.nx:
            ix = self.nx - 1
        if iy < 0:
            iy = 0
        elif iy >= self.ny:
            iy = self.ny - 1
        return self.data[iy * self.nx + ix]

    def local_max(self, x: float, y: float, radius_cells: int = 1) -> float:
        nx = self.nx
        ny = self.ny
        data = self.data
        ix = int(x / self.res)
        iy = int(y / self.res)
        x0 = max(0, ix - radius_cells)
        x1 = min(nx - 1, ix + radius_cells)
        y0 = max(0, iy - radius_cells)
        y1 = min(ny - 1, iy + radius_cells)
        best = 0.0
        for row in range(y0, y1 + 1):
            base = row * nx
            for col in range(x0, x1 + 1):
                v = data[base + col]
                if v > best:
                    best = v
        return best

    def raster(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> None:
        res = self.res
        nx = self.nx
        ny = self.ny
        data = self.data
        coarse = self.coarse
        cnx = self.cnx
        cny = self.cny
        cscale = 1.0 / self.cres

        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        distance = math.hypot(dx, dy)
        if not math.isfinite(distance) or distance <= 0.0:
            return
        steps = min(4096, max(1, int(min(distance, 2000.0) / res) + 1))
        inv = 1.0 / steps

        for step in range(steps + 1):
            t = step * inv
            px = x0 + dx * t
            py = y0 + dy * t
            pz = z0 + (z1 - z0) * t

            ix = int(px / res)
            iy = int(py / res)
            if ix < 0:
                ix = 0
            elif ix >= nx:
                ix = nx - 1
            if iy < 0:
                iy = 0
            elif iy >= ny:
                iy = ny - 1
            cell = iy * nx + ix
            if pz > data[cell]:
                data[cell] = pz

            cx = int(px * cscale)
            cy = int(py * cscale)
            if cx < 0:
                cx = 0
            elif cx >= cnx:
                cx = cnx - 1
            if cy < 0:
                cy = 0
            elif cy >= cny:
                cy = cny - 1
            coarse_cell = cy * cnx + cx
            if pz > coarse[coarse_cell]:
                coarse[coarse_cell] = pz

    def rect_max(self, x0: float, y0: float, x1: float, y1: float, budget: int = 2048):
        """Return ``(height, x, y)`` of the tallest coarse cell in the box."""

        cres = self.cres
        cnx = self.cnx
        cny = self.cny
        cx0 = int(x0 / cres)
        cx1 = int(x1 / cres)
        cy0 = int(y0 / cres)
        cy1 = int(y1 / cres)
        if cx0 < 0:
            cx0 = 0
        if cy0 < 0:
            cy0 = 0
        if cx1 >= cnx:
            cx1 = cnx - 1
        if cy1 >= cny:
            cy1 = cny - 1
        if cx1 < cx0:
            cx1 = cx0
        if cy1 < cy0:
            cy1 = cy0

        stride = 1
        width = cx1 - cx0 + 1
        height = cy1 - cy0 + 1
        while width * height > budget and stride < 16:
            stride += 1
            width = (cx1 - cx0) // stride + 1
            height = (cy1 - cy0) // stride + 1

        coarse = self.coarse
        best = -1.0
        best_x = cx0
        best_y = cy0
        for cy in range(cy0, cy1 + 1, stride):
            base = cy * cnx
            for cx in range(cx0, cx1 + 1, stride):
                value = coarse[base + cx]
                if value > best:
                    best = value
                    best_x = cx
                    best_y = cy
        return best, (best_x + 0.5) * cres, (best_y + 0.5) * cres

    def rows(self) -> list[list[float]]:
        nx = self.nx
        ny = self.ny
        data = self.data
        if _np is not None:
            # Bulk reshape is the fast part.  Rounding stays in Python so the
            # numpy and stdlib paths return bit-identical grids.
            shaped = _np.asarray(data, dtype=_np.float64).reshape(ny, nx)
            return [[round(value, 3) for value in row] for row in shaped.tolist()]
        return [
            [round(data[row * nx + col], 3) for col in range(nx)]
            for row in range(ny)
        ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clamp_res(value) -> float:
    try:
        res = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(res) or res <= 0.0:
        return 1.0
    return min(max(res, 0.5), 10.0)


def _move_time(distance: float, speed: float, accel: float) -> float:
    """Trapezoidal (or triangular) move time in seconds."""

    if distance <= 0.0 or speed <= 0.0:
        return 0.0
    if accel <= 0.0:
        return distance / speed
    ramp = speed * speed / accel
    if distance >= ramp:
        return distance / speed + speed / accel
    return 2.0 * math.sqrt(distance / accel)


def _family(material: str) -> str:
    text = material.upper()
    for name in ("PETG", "PLA", "ABS", "ASA", "TPU", "PC"):
        if name in text:
            return name
    if "NYLON" in text or "PA" in text:
        return "PA"
    return text


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


def simulate(
    path_or_parsed,
    *,
    profile="bambu_p2s",
    grid_res_mm: float = 1.0,
    dark_filament: bool = False,
    max_uncompressed_bytes: int | None = None,
) -> SimulationResult:
    """Run every check over ``path_or_parsed`` and return a result.

    ``path_or_parsed`` may be a path, raw gcode text, or an already parsed
    :class:`~printguard.parser.ParsedGcode`.  ``profile`` may be a profile id,
    an alias, or a :class:`~printguard.profiles.PrinterProfile`.
    """

    started = time.perf_counter()

    prof = profile if isinstance(profile, PrinterProfile) else get_profile(profile)
    if isinstance(path_or_parsed, ParsedGcode):
        parsed = path_or_parsed
    elif max_uncompressed_bytes is not None:
        parsed = load_gcode_or_3mf(
            path_or_parsed, max_uncompressed_bytes=max_uncompressed_bytes
        )
    else:
        parsed = load_gcode_or_3mf(path_or_parsed)

    res = _clamp_res(grid_res_mm)
    moves = parsed.moves
    total_moves = len(moves)

    materials = [str(item).upper() for item in parsed.materials] or ["PLA"]
    primary = materials[0]
    primary_family = _family(primary)
    flow_limit = (
        prof.max_flow_petg_mm3_s
        if "PETG" in primary_family
        else prof.max_flow_pla_mm3_s
    )
    top_limit = (
        _TOP_SKIN_LIMIT_DARK_MM_S if dark_filament else _TOP_SKIN_LIMIT_MM_S
    )

    hm = _HeightMap(prof.bed_x_mm, prof.bed_y_mm, res)
    bx0, by0, bx1, by1 = prof.usable_bounds_xy()

    gantry_zone = next((zone for zone in prof.zones if zone.name == "x_gantry"), None)
    gantry_dz = gantry_zone.z_min_mm if gantry_zone is not None else 25.0
    reach = 0.0
    for zone in prof.zones:
        if zone.name == "x_gantry":
            continue
        reach = max(reach, zone.dx_neg_mm, zone.dx_pos_mm, zone.dy_neg_mm, zone.dy_pos_mm)
    if reach <= 0.0:
        reach = 43.0

    findings: list[Finding] = []
    risk_points: list[dict] = []
    seen: set[tuple[str, int]] = set()
    counts: dict[str, int] = {}
    key_flags: dict[int, tuple[str, str]] = {}

    max_findings_per_code = 250

    def flag(index: int | None, severity: str, code: str) -> None:
        if index is None:
            return
        current = key_flags.get(index)
        if current is None or _SEVERITY_RANK.get(severity, 0) >= _SEVERITY_RANK.get(
            current[0], 0
        ):
            key_flags[index] = (severity, code)

    def add(
        code: str,
        severity: str,
        layer: int,
        x: float | None,
        y: float | None,
        z: float | None,
        message: str,
        suggestion: str,
        metrics: dict | None = None,
        index: int | None = None,
    ) -> None:
        counts[code] = counts.get(code, 0) + 1
        if counts[code] > max_findings_per_code:
            return
        layer_int = int(layer) if layer >= 0 else 0
        dedupe_key = (code, layer_int)
        flag(index, severity, code)
        if dedupe_key in seen:
            return
        seen.add(dedupe_key)
        findings.append(
            Finding(
                code,
                severity,
                layer_int,
                None if x is None else round(x, 3),
                None if y is None else round(y, 3),
                None if z is None else round(z, 3),
                message,
                suggestion,
                metrics or {},
            )
        )
        if (
            x is not None
            and y is not None
            and z is not None
            and len(risk_points) < 5000
        ):
            risk_points.append(
                {
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "z": round(z, 2),
                    "code": code,
                    "severity": severity,
                }
            )

    # ---- streaming pass -------------------------------------------------

    times = [0.0] * total_moves
    t_cum = 0.0
    current_layer = -1
    layer_acc = 0.0
    layer_times: dict[int, float] = {}
    layer_top_z: dict[int, float] = {}
    layer_e: dict[int, list[float]] = {}
    layer_first_e: dict[int, tuple[float, float, float, float]] = {}

    global_max_z = 0.0
    min_clearance = float("inf")
    collision_checks = 0

    bbox_x0 = float("inf")
    bbox_y0 = float("inf")
    bbox_x1 = float("-inf")
    bbox_y1 = float("-inf")

    total_filament = 0.0
    extrude_moves = 0
    travel_moves = 0
    max_flow = 0.0
    max_speed = 0.0
    float_run = 0.0
    float_start: tuple[float, float, float, int] | None = None
    float_gap = 0.0

    feature_lower: dict[str, str] = {}
    layer_started: set[int] = set()
    has_brim = bool(parsed.metadata.get("has_brim"))
    vfa_lo = prof.vfa_band_hz[0] * 2.0 * _DEFAULT_LINE_WIDTH_MM
    vfa_hi = prof.vfa_band_hz[1] * 2.0 * _DEFAULT_LINE_WIDTH_MM
    prev_tool = moves[0].tool if total_moves else 0

    for index in range(total_moves):
        mv = moves[index]

        x0 = mv.x0
        y0 = mv.y0
        z0 = mv.z0
        x1 = mv.x1
        y1 = mv.y1
        z1 = mv.z1
        layer = mv.layer
        extrude = mv.extrude_mm
        is_extrude = extrude > 0.0
        is_model = mv.feature_type != "Start" and mv.feature_type != "End"

        if layer != current_layer:
            if current_layer >= 0:
                layer_times[current_layer] = layer_acc
            layer_acc = 0.0
            current_layer = layer

        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        try:
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        except OverflowError:
            distance = float("inf")
        extreme_coord = (
            not math.isfinite(distance)
            or abs(x1) > 1e6
            or abs(y1) > 1e6
            or abs(z1) > 1e6
        )
        speed = mv.feed_mm_min / 60.0
        if speed <= 0.0 or not math.isfinite(speed):
            speed = 1.0
        dt = _move_time(distance if not extreme_coord else 0.0, speed, prof.max_accel_mm_s2)
        t_cum += dt
        times[index] = t_cum
        layer_acc += dt
        if not extreme_coord and speed > max_speed:
            max_speed = speed

        if mv.tool != prev_tool:
            flag(index, "SWAP", "TOOL_SWAP")
            prev_tool = mv.tool

        if not is_model:
            continue

        if extreme_coord:
            add(
                "OUT_OF_BOUNDS",
                "FAIL",
                layer,
                max(-1e6, min(1e6, x1)) if math.isfinite(x1) else 0.0,
                max(-1e6, min(1e6, y1)) if math.isfinite(y1) else 0.0,
                max(-1e6, min(1e6, z1)) if math.isfinite(z1) else 0.0,
                "Extreme coordinates exceed safe printer bounds.",
                "Rescale or re-slice the model with normal millimetre coordinates.",
                {},
                index,
            )
            continue

        if is_extrude:
            extrude_moves += 1
            total_filament += extrude
            if not has_brim and "brim" in mv.feature_type.lower():
                has_brim = True
            if layer not in layer_started:
                layer_started.add(layer)
                flag(index, "INFO", "LAYER_START")
        else:
            travel_moves += 1

        if is_extrude:
            if x1 < bbox_x0:
                bbox_x0 = x1
            if x1 > bbox_x1:
                bbox_x1 = x1
            if y1 < bbox_y0:
                bbox_y0 = y1
            if y1 > bbox_y1:
                bbox_y1 = y1
            if z1 > layer_top_z.get(layer, 0.0):
                layer_top_z[layer] = z1

        # -- 7. bed bounds -------------------------------------------------
        out_of_usable_extrude = is_extrude and (
            x1 < bx0 - 0.05
            or x1 > bx1 + 0.05
            or y1 < by0 - 0.05
            or y1 > by1 + 0.05
            or z1 > prof.usable_z_mm + 0.05
        )
        out_of_machine_move = (
            x1 < -5.0
            or x1 > prof.bed_x_mm + 5.0
            or y1 < -5.0
            or y1 > prof.bed_y_mm + 5.0
            or z1 < -0.5
            or z1 > prof.usable_z_mm + 0.05
        )
        if out_of_usable_extrude or out_of_machine_move:
            add(
                "OUT_OF_BOUNDS",
                "FAIL",
                layer,
                x1,
                y1,
                z1,
                "Move outside the usable bed area.",
                "Rescale or recentre the model before slicing; the toolhead "
                "cannot reach this point.",
                {
                    "x": round(x1, 2),
                    "y": round(y1, 2),
                    "z": round(z1, 2),
                    "bounds": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                },
                index,
            )

        # -- 1. swept-volume collision ------------------------------------
        if z1 < global_max_z - 0.5:
            collision_checks += 1
            peak, px, py = hm.rect_max(
                min(x0, x1) - reach,
                min(y0, y1) - reach,
                max(x0, x1) + reach,
                max(y0, y1) + reach,
            )
            gap = peak - z1
            if gap > 0.05:
                if gap >= gantry_dz:
                    add(
                        "COLLISION_GANTRY",
                        "FAIL",
                        layer,
                        px,
                        py,
                        z1,
                        "The X gantry passes below already printed material.",
                        "Print one object at a time, or raise sequential "
                        "printing clearance above the gantry band.",
                        {"gap_mm": round(gap, 2), "gantry_mm": round(gantry_dz, 2)},
                        index,
                    )
                else:
                    collides, clearance = prof.collides_directional(
                        px - x1, py - y1, gap, prof.safety_margin_mm
                    )
                    if clearance < min_clearance:
                        min_clearance = clearance
                    if collides:
                        add(
                            "COLLISION_TOOLHEAD",
                            "FAIL",
                            layer,
                            px,
                            py,
                            z1,
                            "The toolhead envelope intersects printed material.",
                            "Add a Z hop, reorder the print, or clear the "
                            "toolhead path around this feature.",
                            {
                                "clearance_mm": round(clearance, 2),
                                "gap_mm": round(gap, 2),
                            },
                            index,
                        )
                    elif clearance < prof.safety_margin_mm:
                        add(
                            "TIGHT_CLEARANCE",
                            "WARN",
                            layer,
                            px,
                            py,
                            z1,
                            "Toolhead clearance is below the profile safety margin.",
                            "Raise the safety margin or reduce the duct reach "
                            "in the profile for this machine.",
                            {
                                "clearance_mm": round(clearance, 2),
                                "margin_mm": prof.safety_margin_mm,
                            },
                            index,
                        )

        # -- 2. floating / unsupported extrusion --------------------------
        if is_extrude and distance > 0.0:
            feature_text = feature_lower.get(mv.feature_type)
            if feature_text is None:
                feature_text = mv.feature_type.lower()
                feature_lower[mv.feature_type] = feature_text
            is_bridging_fill = (
                "infill" in feature_text
                or "top" in feature_text
                or "solid" in feature_text
                or "bridge" in feature_text
                or "ironing" in feature_text
            )
            min_span = _FLOAT_BRIDGE_MAX_MM if is_bridging_fill else _FLOAT_MIN_RUN_MM
            sup_r = 6 if is_bridging_fill else 1

            if distance <= 3.0:
                support = max(
                    hm.local_max(x0, y0, sup_r),
                    hm.local_max((x0 + x1) * 0.5, (y0 + y1) * 0.5, sup_r),
                    hm.local_max(x1, y1, sup_r),
                )
                gap = z1 - support
                if gap >= _FLOAT_MIN_GAP_MM:
                    if float_run == 0.0:
                        float_start = (x1, y1, z1, layer)
                        float_gap = gap
                    elif gap < float_gap:
                        float_gap = gap
                    float_run += distance
                else:
                    if float_run >= min_span and float_start is not None:
                        add(
                            "FLOATING_EXTRUSION",
                            "FAIL",
                            float_start[3],
                            float_start[0],
                            float_start[1],
                            float_start[2],
                            "Material is extruded in mid-air with no support below.",
                            "Enable supports, add a support blocker, or orient the "
                            "model so this span is shorter than 4 mm.",
                            {
                                "run_mm": round(float_run, 2),
                                "gap_mm": round(float_gap, 2),
                            },
                            index,
                        )
                    float_run = 0.0
                    float_start = None
                    float_gap = 0.0
            else:
                n_sub = min(24, max(2, int(distance / 2.0)))
                step_d = distance / n_sub
                for s_i in range(n_sub):
                    t_sub = (s_i + 0.5) / n_sub
                    sx = x0 + dx * t_sub
                    sy = y0 + dy * t_sub
                    support = hm.local_max(sx, sy, sup_r)
                    gap = z1 - support
                    if gap >= _FLOAT_MIN_GAP_MM:
                        if float_run == 0.0:
                            float_start = (sx, sy, z1, layer)
                            float_gap = gap
                        elif gap < float_gap:
                            float_gap = gap
                        float_run += step_d
                    else:
                        if float_run >= min_span and float_start is not None:
                            add(
                                "FLOATING_EXTRUSION",
                                "FAIL",
                                float_start[3],
                                float_start[0],
                                float_start[1],
                                float_start[2],
                                "Material is extruded in mid-air with no support below.",
                                "Enable supports, add a support blocker, or orient the "
                                "model so this span is shorter than 4 mm.",
                                {
                                    "run_mm": round(float_run, 2),
                                    "gap_mm": round(float_gap, 2),
                                },
                                index,
                            )
                        float_run = 0.0
                        float_start = None
                        float_gap = 0.0

        # -- 3. top surface ripple ----------------------------------------
        if is_extrude:
            feature_text = feature_lower.get(mv.feature_type)
            if feature_text is None:
                feature_text = mv.feature_type.lower()
                feature_lower[mv.feature_type] = feature_text
            is_top = (
                "top" in feature_text
                or "skin" in feature_text
            ) and ("bottom" not in feature_text)
            if is_top and speed > top_limit:
                add(
                    "TOP_SKIN_RIPPLE",
                    "WARN",
                    layer,
                    x1,
                    y1,
                    z1,
                    "Top surface printed above the ripple-free speed.",
                    "Slow top surfaces to 90-100 mm/s or lower the flow for "
                    "the top layer.",
                    {"speed_mm_s": round(speed, 2), "limit": top_limit},
                    index,
                )

            # -- 8b. VFA ringing ------------------------------------------
            if vfa_lo <= speed <= vfa_hi and (
                "wall" in feature_text
                or "perimeter" in feature_text
                or "outer" in feature_text
            ):
                add(
                    "VFA_RINGING_RISK",
                    "INFO",
                    layer,
                    x1,
                    y1,
                    z1,
                    "Wall speed sits inside the machine VFA band.",
                    "Shift the wall speed out of the VFA band, for example "
                    "below the lower edge or well above the upper edge.",
                    {
                        "speed_mm_s": round(speed, 2),
                        "band_mm_s": [round(vfa_lo, 2), round(vfa_hi, 2)],
                    },
                    index,
                )

            # -- 5b. volumetric flow --------------------------------------
            if distance > 0.0 and dt > 0.0:
                flow = extrude * FILAMENT_AREA_MM2 / dt
                if flow > max_flow:
                    max_flow = flow
                if flow > flow_limit:
                    add(
                        "OVER_VOLUMETRIC_FLOW",
                        "FAIL",
                        layer,
                        x1,
                        y1,
                        z1,
                        "Volumetric flow exceeds the hotend limit for this material.",
                        "Lower the speed or layer height on this feature, or "
                        "raise the profile flow limit after a flow test.",
                        {
                            "flow_mm3_s": round(flow, 2),
                            "limit_mm3_s": flow_limit,
                            "material": primary,
                        },
                        index,
                    )

            # -- 8a. seam under-extrusion data (normalised E per mm) ------
            if distance > 0.3:
                e_rate = extrude / distance
                bucket = layer_e.get(layer)
                if bucket is None:
                    bucket = []
                    layer_e[layer] = bucket
                    layer_first_e[layer] = (e_rate, x1, y1, z1)
                bucket.append(e_rate)

        # -- height map update -------------------------------------------
        if is_extrude:
            hm.raster(x0, y0, z0, x1, y1, z1)
            if z1 > global_max_z:
                global_max_z = z1

    if current_layer >= 0:
        layer_times[current_layer] = layer_acc

    if float_run >= _FLOAT_MIN_RUN_MM and float_start is not None:
        add(
            "FLOATING_EXTRUSION",
            "FAIL",
            float_start[3],
            float_start[0],
            float_start[1],
            float_start[2],
            "Material is extruded in mid-air with no support below.",
            "Enable supports, add a support blocker, or orient the model so "
            "this span is shorter than 4 mm.",
            {"run_mm": round(float_run, 2), "gap_mm": round(float_gap, 2)},
            None,
        )

    # ---- 5. layer cooling ------------------------------------------------

    short_layers = 0
    for layer, elapsed in sorted(layer_times.items()):
        top_z = layer_top_z.get(layer, 0.0)
        if top_z >= 8.0 and elapsed < _SHORT_LAYER_S and short_layers < 12:
            short_layers += 1
            add(
                "SHORT_LAYER_COOL_TIME",
                "WARN",
                layer,
                None,
                None,
                top_z,
                "Layer finishes faster than the minimum cooling time.",
                "Raise the minimum layer time, add a cooling tower, or print "
                "two copies so each layer cools.",
                {
                    "layer_time_s": round(elapsed, 2),
                    "minimum_s": _SHORT_LAYER_S,
                },
            )

    # ---- 8a. seam under-extrusion ---------------------------------------

    for layer, first in sorted(layer_first_e.items()):
        values = layer_e.get(layer)
        if not values:
            continue
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            median = ordered[mid]
        else:
            median = (ordered[mid - 1] + ordered[mid]) / 2.0
        if median <= 0.0:
            continue
        first_e, first_x, first_y, first_z = first
        if first_e < median * 0.35:
            add(
                "SEAM_UNDER_EXTRUSION",
                "WARN",
                layer,
                first_x,
                first_y,
                first_z,
                "First extrusion of the layer is starved after the seam.",
                "Increase the de-retraction length or prime amount for this "
                "material so the seam closes.",
                {"first_e_per_mm": round(first_e, 4), "median_e_per_mm": round(median, 4)},
            )

    # ---- 4. adhesion and warp -------------------------------------------

    height = parsed.max_z_mm or (layer_top_z.get(max(layer_top_z), 0.0) if layer_top_z else 0.0)
    if bbox_x1 > bbox_x0 and bbox_y1 > bbox_y0:
        width = bbox_x1 - bbox_x0
        depth = bbox_y1 - bbox_y0
        footprint = min(width, depth)
        if height > 30.0 and footprint > 0.0 and height / footprint > 3.5:
            add(
                "BED_ADHESION_TIPOVER",
                "WARN",
                0,
                (bbox_x0 + bbox_x1) / 2.0,
                (bbox_y0 + bbox_y1) / 2.0,
                height,
                "Tall narrow model has a high tip-over risk.",
                "Add a brim, slow the first layers, or lay the model down so "
                "the height to width ratio drops below 3.5.",
                {
                    "height_mm": round(height, 2),
                    "footprint_mm": round(footprint, 2),
                    "ratio": round(height / footprint, 2),
                },
                None,
            )
        if height < 6.0 and (width > 150.0 or depth > 150.0) and not has_brim:
            add(
                "CORNER_WARP_RISK",
                "WARN",
                0,
                (bbox_x0 + bbox_x1) / 2.0,
                (bbox_y0 + bbox_y1) / 2.0,
                height,
                "Large flat slab has long unsupported corners.",
                "Add a brim, raise the bed temperature for the first layer, "
                "or split the model into smaller plates.",
                {
                    "width_mm": round(width, 2),
                    "depth_mm": round(depth, 2),
                    "height_mm": round(height, 2),
                },
                None,
            )

    # ---- 4b. thin tall perimeter wall collapse ----------------------------

    hm_nx = hm.nx
    hm_ny = hm.ny
    hm_res = hm.res
    hm_data = hm.data
    step_1mm = max(1, int(round(1.0 / hm_res)))
    thin_set: set[tuple[int, int]] = set()
    if hm_nx > 2 * step_1mm and hm_ny > 2 * step_1mm:
        for iy in range(step_1mm, hm_ny - step_1mm):
            row_off = iy * hm_nx
            row_up = (iy - step_1mm) * hm_nx
            row_dn = (iy + step_1mm) * hm_nx
            for ix in range(step_1mm, hm_nx - step_1mm):
                zc = hm_data[row_off + ix]
                if zc < 4.0:
                    continue
                x_thin = (
                    (zc - hm_data[row_off + ix - step_1mm] >= 4.0)
                    and (zc - hm_data[row_off + ix + step_1mm] >= 4.0)
                )
                y_thin = (
                    (zc - hm_data[row_up + ix] >= 4.0)
                    and (zc - hm_data[row_dn + ix] >= 4.0)
                )
                if x_thin or y_thin:
                    thin_set.add((ix, iy))

    if thin_set:
        unvisited = set(thin_set)
        long_runs: list[list[tuple[int, int]]] = []
        best_run: list[tuple[int, int]] = []
        while unvisited:
            seed = unvisited.pop()
            comp: list[tuple[int, int]] = []
            stack = [seed]
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                for ny_i in (cy - 1, cy, cy + 1):
                    for nx_i in (cx - 1, cx, cx + 1):
                        nb = (nx_i, ny_i)
                        if nb in unvisited:
                            unvisited.remove(nb)
                            stack.append(nb)
            if len(comp) * hm_res >= 10.0:
                long_runs.append(comp)
                if len(comp) > len(best_run):
                    best_run = comp
        if long_runs:
            peak_ix, peak_iy = max(
                best_run, key=lambda cell: hm_data[cell[1] * hm_nx + cell[0]]
            )
            max_wall_z = max(
                hm_data[cell[1] * hm_nx + cell[0]]
                for comp in long_runs
                for cell in comp
            )
            add(
                "THIN_TALL_WALL_COLLAPSE",
                "WARN",
                0,
                (peak_ix + 0.5) * hm_res,
                (peak_iy + 0.5) * hm_res,
                hm_data[peak_iy * hm_nx + peak_ix],
                "Tall unsupported perimeter fin risks buckling or nozzle knock-over.",
                "Eliminate sharp height drops around outer perimeters or use a full solid base skirt.",
                {
                    "thin_cells": len(thin_set),
                    "longest_run_cells": len(best_run),
                    "runs_ge_10": len(long_runs),
                    "max_wall_z_mm": round(max_wall_z, 2),
                },
                None,
            )

    # ---- 8d. coarse stair-step top surfaces ------------------------------

    sorted_top_z = [
        layer_top_z[lyr]
        for lyr in sorted(layer_top_z)
        if layer_top_z[lyr] > 0.0
    ]
    layer_dzs = [
        sorted_top_z[i] - sorted_top_z[i - 1]
        for i in range(1, len(sorted_top_z))
        if 0.01 < (sorted_top_z[i] - sorted_top_z[i - 1]) < 1.0
    ]
    if len(layer_dzs) >= 5 and hm_nx >= 3 and hm_ny >= 3:
        layer_dzs.sort()
        mid_dz = len(layer_dzs) // 2
        if len(layer_dzs) % 2:
            median_dz = layer_dzs[mid_dz]
        else:
            median_dz = (layer_dzs[mid_dz - 1] + layer_dzs[mid_dz]) / 2.0
        if median_dz >= 0.18:
            interior_cells = 0
            shallow_cells = 0
            sum_sx = 0.0
            sum_sy = 0.0
            sum_sz = 0.0
            two_res = 2.0 * hm_res
            for iy in range(1, hm_ny - 1):
                row_off = iy * hm_nx
                row_up = (iy - 1) * hm_nx
                row_dn = (iy + 1) * hm_nx
                for ix in range(1, hm_nx - 1):
                    zc = hm_data[row_off + ix]
                    if zc <= 2.5:
                        continue
                    zx0 = hm_data[row_off + ix - 1]
                    zx1 = hm_data[row_off + ix + 1]
                    zy0 = hm_data[row_up + ix]
                    zy1 = hm_data[row_dn + ix]
                    if zx0 <= 2.5 or zx1 <= 2.5 or zy0 <= 2.5 or zy1 <= 2.5:
                        continue
                    interior_cells += 1
                    gx = (zx1 - zx0) / two_res
                    gy = (zy1 - zy0) / two_res
                    grad = math.hypot(gx, gy)
                    if 0.035 < grad < 0.27:
                        shallow_cells += 1
                        sum_sx += (ix + 0.5) * hm_res
                        sum_sy += (iy + 0.5) * hm_res
                        sum_sz += zc
            if interior_cells >= 100 and (shallow_cells / interior_cells) >= 0.30:
                add(
                    "COARSE_STAIR_STEP_TOP",
                    "WARN",
                    0,
                    sum_sx / shallow_cells,
                    sum_sy / shallow_cells,
                    sum_sz / shallow_cells,
                    "Shallow curved top slopes show visible stair-stepping at coarse layer height.",
                    "Lower the layer height (0.08-0.12 mm) or enable adaptive layer height on shallow slopes.",
                    {
                        "median_layer_height_mm": round(median_dz, 4),
                        "shallow_cell_pct": round(100.0 * shallow_cells / interior_cells, 2),
                        "shallow_cells": shallow_cells,
                        "interior_cells": interior_cells,
                    },
                    None,
                )

    # ---- 8c. chamber warp -------------------------------------------------

    warp_materials = ("ABS", "ASA", "PC", "PA")
    if primary_family in warp_materials:
        add(
            "CHAMBER_WARP_RISK",
            "WARN",
            0,
            None,
            None,
            None,
            f"{primary_family} shrinks while cooling and needs a stable chamber.",
            "Use an enclosure and let the chamber soak before the first layer.",
            {"material": primary_family},
            None,
        )
    elif primary_family == "PETG" and bbox_x1 > bbox_x0 and bbox_y1 > bbox_y0:
        width = bbox_x1 - bbox_x0
        depth = bbox_y1 - bbox_y0
        if width > 150.0 or depth > 150.0:
            add(
                "CHAMBER_WARP_RISK",
                "WARN",
                0,
                (bbox_x0 + bbox_x1) / 2.0,
                (bbox_y0 + bbox_y1) / 2.0,
                height,
                "Large PETG part is prone to corner lift.",
                "Add a brim and keep the chamber above 25 C for the whole "
                "print.",
                {"width_mm": round(width, 2), "depth_mm": round(depth, 2)},
                None,
            )

    # ---- 6. purge and retraction health ---------------------------------

    purge_total = 0.0
    known_swaps = 0
    unknown_swaps = 0
    for event in parsed.flush_events:
        from_family = _family(event.from_material)
        to_family = _family(event.to_material)
        if from_family != to_family:
            known_swaps += 1
            if event.flush_mm3 < 0.0:
                unknown_swaps += 1
            else:
                purge_total += event.flush_mm3
        if from_family == to_family:
            continue
        if event.flush_mm3 < 0.0:
            add(
                "LOW_FLUSH_POLYMER_MIX",
                "WARN",
                event.layer,
                None,
                None,
                None,
                f"Flush volume is not reported for {from_family} to {to_family}.",
                "Set a flush volume of at least 700 mm3 for a polymer swap, "
                "then confirm it in the slicer preview.",
                {
                    "from": event.from_material,
                    "to": event.to_material,
                    "flush_mm3": None,
                },
                None,
            )
        elif event.flush_mm3 < _MIN_FLUSH_MM3:
            add(
                "LOW_FLUSH_POLYMER_MIX",
                "FAIL",
                event.layer,
                None,
                None,
                None,
                f"Purge of {event.flush_mm3:.0f} mm3 is below the 700 mm3 "
                f"minimum for a {from_family} to {to_family} swap.",
                "Raise the flush volume for this filament pair; a short purge "
                "leaves mixed polymer in the nozzle.",
                {
                    "from": event.from_material,
                    "to": event.to_material,
                    "flush_mm3": round(event.flush_mm3, 1),
                    "minimum_mm3": _MIN_FLUSH_MM3,
                },
                None,
            )

    model_mm3 = total_filament * FILAMENT_AREA_MM2
    if purge_total > 0.0 and model_mm3 > 0.0:
        ratio = purge_total / model_mm3
        if ratio > 0.5:
            add(
                "HIGH_PURGE_RATIO",
                "WARN",
                0,
                None,
                None,
                None,
                "Purge volume is more than half of the model volume.",
                "Group parts by colour, reduce the flush multiplier, or print "
                "the model in one material.",
                {
                    "purge_mm3": round(purge_total, 1),
                    "model_mm3": round(model_mm3, 1),
                    "ratio": round(ratio, 3),
                },
                None,
            )

    retractions = int(parsed.metadata.get("retractions") or 0)
    if total_moves > 0:
        retract_ratio = retractions / total_moves
        mm_per_retract = (total_filament / retractions) if retractions > 0 else 999.0
        if retractions >= 25 and (retract_ratio > 0.18 or mm_per_retract < 0.6):
            add(
                "RAPID_RETRACTION_HEAT_CREEP",
                "WARN",
                0,
                None,
                None,
                None,
                "Very high retraction count can pull heat up the cold zone.",
                "Increase the retraction trigger distance, lower the "
                "retraction speed, or add a heat break fan.",
                {
                    "retractions": retractions,
                    "retract_ratio": round(retract_ratio, 4),
                    "mm_per_retract": round(mm_per_retract, 3),
                },
                None,
            )

    if total_moves == 0:
        add(
            "NO_MOVES",
            "WARN",
            0,
            None,
            None,
            None,
            "No printable moves were found in the input.",
            "Check that the file is a sliced G-code or 3MF with a plate G-code.",
            {},
            None,
        )

    # ---- verdict ---------------------------------------------------------

    severities = {finding.severity for finding in findings}
    if "FAIL" in severities:
        verdict = "FAIL"
    elif "WARN" in severities:
        verdict = "WARN"
    else:
        verdict = "PASS"

    findings.sort(key=lambda f: (_SEV_ORDER.get(f.severity, 3), f.layer, f.code))

    # ---- animation trace -------------------------------------------------

    selected = _select_trace_indices(key_flags, total_moves)
    trace: list[dict] = []
    for index in selected:
        mv = moves[index]
        previous = times[index - 1] if index > 0 else 0.0
        delta_t = times[index] - previous
        flow = (
            mv.extrude_mm * FILAMENT_AREA_MM2 / delta_t
            if delta_t > 0.0 and mv.extrude_mm > 0.0
            else 0.0
        )
        severity, code = key_flags.get(index, (None, None))
        trace.append(
            {
                "l": mv.layer,
                "x0": round(mv.x0, 3),
                "y0": round(mv.y0, 3),
                "z0": round(mv.z0, 3),
                "x1": round(mv.x1, 3),
                "y1": round(mv.y1, 3),
                "z1": round(mv.z1, 3),
                "t": round(times[index], 3),
                "tr": mv.tool,
                "spd": round(mv.feed_mm_min / 60.0, 2),
                "flw": round(flow, 3),
                "sev": severity,
                "code": code,
            }
        )

    elapsed = time.perf_counter() - started

    stats = {
        "material": primary,
        "materials": materials,
        "extrude_moves": extrude_moves,
        "travel_moves": travel_moves,
        "retractions": retractions,
        "filament_mm": round(total_filament, 2),
        "extruded_mm3": round(model_mm3, 2),
        "purge_mm3": round(purge_total, 2),
        "polymer_swaps": known_swaps,
        "unknown_flush_swaps": unknown_swaps,
        "max_flow_mm3_s": round(max_flow, 2),
        "flow_limit_mm3_s": flow_limit,
        "max_speed_mm_s": round(max_speed, 2),
        "max_z_mm": round(parsed.max_z_mm, 3),
        "bed_max_z_mm": round(global_max_z, 3),
        "collision_checks": collision_checks,
        "brim_detected": has_brim,
        "check_counts": dict(sorted(counts.items())),
        "warnings": list(parsed.warnings),
    }

    return SimulationResult(
        ok=verdict != "FAIL",
        verdict=verdict,
        profile_id=prof.id,
        source_name=parsed.source_name,
        elapsed_s=elapsed,
        layer_count=parsed.layer_count,
        move_count=total_moves,
        estimated_time_s=t_cum,
        min_clearance_mm=(
            round(min_clearance, 3) if math.isfinite(min_clearance) else 999.0
        ),
        stats=stats,
        findings=findings,
        heightmap_grid=hm.rows(),
        grid_res_mm=res,
        bed_x_mm=prof.bed_x_mm,
        bed_y_mm=prof.bed_y_mm,
        risk_points=risk_points,
        animation_trace=trace,
    )


def _select_trace_indices(
    key_flags: dict[int, tuple[str, str]], total_moves: int
) -> list[int]:
    """Pick at most ``_TRACE_CAP`` move indices, keeping every flagged move."""

    if total_moves == 0:
        return []

    if len(key_flags) <= _TRACE_CAP:
        selected = sorted(key_flags)
    else:
        ranked = sorted(
            key_flags,
            key=lambda i: (_SEV_ORDER.get(key_flags[i][0], 3), i),
        )
        selected = sorted(ranked[:_TRACE_CAP])

    remaining = _TRACE_CAP - len(selected)
    if remaining <= 0:
        return selected

    chosen = set(selected)
    stride = max(1, total_moves // remaining)
    added = 0
    index = 0
    while index < total_moves and added < remaining:
        if index not in chosen:
            selected.append(index)
            added += 1
        index += stride

    selected.sort()
    return selected
