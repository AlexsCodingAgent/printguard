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

import bisect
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
    "GLOBAL_CODES",
    "LAYER_SCOPED_CODES",
    "CAMERA_VISIBLE_CODES",
    "VISION_REFUSED_CODES",
    "VisionLabelRefused",
    "coordinate_scope",
    "coordinates_expected",
    "active_at_layer_ranges",
    "vision_label_manifest",
    "vision_labels",
    "emit_vision_label",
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
    "PRIME_TOWER_OVERLAP",
    "SLICER_PROJECT_SETTINGS_DRIFT",
    "GEOMETRY_BUDGET_EXCEEDED",
    "NO_MOVES",
)

#: Codes whose finding is physically location-free.  A material, a purge
#: ratio, or a retraction statistic is a property of the whole plate, not of a
#: point in it, so these codes may emit ``None`` for every axis.  This is a
#: contract, not a gap: no coordinate is invented for them.
GLOBAL_CODES = frozenset(
    {
        "NO_MOVES",
        "HIGH_PURGE_RATIO",
        "RAPID_RETRACTION_HEAT_CREEP",
        "LOW_FLUSH_POLYMER_MIX",
        "SLICER_PROJECT_SETTINGS_DRIFT",
        "GEOMETRY_BUDGET_EXCEEDED",
    }
)

#: Codes that describe one *layer* rather than one point.  They carry a Z
#: height (the top of the layer) and no XY position, because the condition is
#: true of the whole slice of the part at that height.
LAYER_SCOPED_CODES = frozenset({"SHORT_LAYER_COOL_TIME"})


def coordinate_scope(code: str) -> str:
    """Return ``"point"``, ``"layer"``, or ``"global"`` for one finding code."""

    if code in GLOBAL_CODES:
        return "global"
    if code in LAYER_SCOPED_CODES:
        return "layer"
    return "point"


def coordinates_expected(code: str) -> bool:
    """True when a finding of ``code`` must carry a full x/y/z point.

    ``False`` means the code is allowed to emit ``None`` axes: global codes by
    physics, layer-scoped codes on X and Y by definition.
    """

    return coordinate_scope(code) == "point"


# ---------------------------------------------------------------------------
# Vision label eligibility
# ---------------------------------------------------------------------------
# A finding is a *process condition*.  A training label is a *visible symptom*.
# Only six of the nineteen codes have a strong camera signature at 1280x720
# from one oblique view (research note D, section 5.6):
#
#   strong   FLOATING_EXTRUSION       -> spaghetti
#   strong   BED_ADHESION_TIPOVER     -> detachment / warp
#   strong   THIN_TALL_WALL_COLLAPSE  -> collapse / layer shift
#   strong   OUT_OF_BOUNDS            -> catastrophic
#   strong   CHAMBER_WARP_RISK        -> warp (slow, 10+ layers)
#   strong   LOW_FLUSH_POLYMER_MIX    -> colour banding
#
# The other thirteen are moderate (needs silhouette), marginal (sub-pixel), or
# have no camera consequence at all (cool time, ringing, purge ratio, clog
# risk).  Labelling frames from those codes teaches a detector that healthy
# prints are failures, so the subset is an allow-list, not a ranking.

#: Sim codes allowed to emit a camera-training label.
CAMERA_VISIBLE_CODES = frozenset(
    {
        "FLOATING_EXTRUSION",
        "BED_ADHESION_TIPOVER",
        "THIN_TALL_WALL_COLLAPSE",
        "OUT_OF_BOUNDS",
        "CHAMBER_WARP_RISK",
        "LOW_FLUSH_POLYMER_MIX",
    }
)

#: Why each refused code may not emit a vision label.  Declared, not inferred.
#: A code added by another lane without a declared reason falls back to
#: :data:`_UNDECLARED_REFUSAL_REASON`: silence is never an allow.
_UNDECLARED_REFUSAL_REASON = (
    "not scored for camera observability, so it is refused until a reason is declared"
)

_VISION_REFUSAL_REASON = {
    "COLLISION_TOOLHEAD": "only the aftermath is visible; the event is faster than a frame",
    "COLLISION_GANTRY": "off-frame and too fast to capture",
    "TIGHT_CLEARANCE": "a near miss is invisible by definition",
    "CORNER_WARP_RISK": "moderate: needs silhouette height, below label confidence",
    "OVER_VOLUMETRIC_FLOW": "moderate: texture only, no distinguishable class",
    "TOP_SKIN_RIPPLE": "marginal at 720p; cosmetic",
    "SEAM_UNDER_EXTRUSION": "marginal at 720p; sub-pixel seam gap",
    "COARSE_STAIR_STEP_TOP": "marginal; cosmetic",
    "SHORT_LAYER_COOL_TIME": "no camera consequence; may surface much later as warp",
    "RAPID_RETRACTION_HEAT_CREEP": "no camera consequence; hotend jam risk hours later",
    "HIGH_PURGE_RATIO": "no camera consequence; purge happens off the bed",
    "VFA_RINGING_RISK": "no camera consequence at 480-720p",
    "GEOMETRY_BUDGET_EXCEEDED": "job exceeded geometry sampling budget, no frame label",
    "NO_MOVES": "nothing is printed, so there is no frame to label",
}

#: Codes that exist in the vocabulary but may never produce a vision label.
VISION_REFUSED_CODES = frozenset(CHECK_CODES) - CAMERA_VISIBLE_CODES


class VisionLabelRefused(ValueError):
    """Raised when a caller asks for a vision label from an ineligible code."""


#: How long a defect stays visible after the layer that first reported it.
#:
#: ``geometry``: every layer from onset up to the last layer that extrudes
#: within ``_PERSIST_RADIUS_MM`` of the reported point.  The simulator has no
#: notion of part identity, so a radius is the declared proxy for "the same
#: object is still being printed there".
#: ``plate``: onset to the last layer of the print; the condition is a property
#: of the whole build.
#: ``layer``: onset only; the band extent is not knowable from the G-code.
_PERSISTENCE_POLICY = {
    "FLOATING_EXTRUSION": "geometry",
    "BED_ADHESION_TIPOVER": "geometry",
    "THIN_TALL_WALL_COLLAPSE": "geometry",
    "OUT_OF_BOUNDS": "plate",
    "CHAMBER_WARP_RISK": "plate",
    "LOW_FLUSH_POLYMER_MIX": "layer",
}

#: Default XY sphere of influence for a geometry-anchored defect, in mm.
#: One part's worth of material in the build plane; it is wider than the P2S
#: duct shroud reach (24-43 mm is the toolhead, not the part) and narrower than
#: a full plate, so a second object on the far side of the bed cannot inherit
#: the label.
_PERSIST_RADIUS_MM = 25.0

#: Wider radius for a tip-over: the parted object lies displaced by up to its
#: own height, so the neighbourhood must cover the part, not a local patch.
_PERSIST_RADIUS_BY_CODE = {"BED_ADHESION_TIPOVER": 60.0}

#: Cell size of the per-layer occupancy index used to end a persistent label.
_PERSIST_CELL_MM = 4.0



_DEFAULT_LINE_WIDTH_MM = 0.42
_TOP_SKIN_LIMIT_MM_S = 205.0
_TOP_SKIN_LIMIT_DARK_MM_S = 90.0
_FLOAT_MIN_RUN_MM = 4.0
#: A run explicitly tagged ``Bridge`` / ``Internal Bridge`` may span further
#: than an ordinary unsupported wall before it is a FAIL.  Un-tagged runs keep
#: the 4 mm limit: a feature tag has to be earned by the slice, not assumed.
_MAX_BRIDGE_SPAN_MM = 16.0
_FLOAT_MIN_GAP_MM = 0.5
_SHORT_LAYER_S = 6.0
_MIN_FLUSH_MM3 = 700.0
_TRACE_CAP = 8000
_SEVERITY_RANK = {"FAIL": 3, "WARN": 2, "SWAP": 2, "INFO": 1}

#: Support is analysed per height-map cell.  The cell is the model's declared
#: quantisation, not a hidden tolerance: a subdivision gap narrower than one
#: cell leaves the same cells behind, and a wider gap is a real hole.
#: Material within this distance of a span's own height is not "below" it.
_SUPPORT_EPS_MM = 1e-6
#: Heights closer than this are the same peak when picking a report point.
_HEIGHT_EPS_MM = 1e-9
#: A cell is top-exposed when nothing above it exceeds this tolerance.
_TOP_EXPOSED_TOL_MM = 0.05
#: Cap on deferred top-exposure candidates kept in memory.
_TOP_CANDIDATE_CAP = 50000
#: Material within this radius below a span is *contact* support: the path is
#: resting on something.  One line width, so grid cells cannot hide a gap.
_CONTACT_RADIUS_MM = 1.0
#: Material within this radius below a span makes a contact-free stretch a
#: *bridged* gap rather than an opening.  Six millimetres is the widest gap
#: between sparse-infill lines that a solid top routinely spans.
_BRIDGE_RADIUS_MM = 6.0
#: One bead.  Two deposited pieces closer than this are the same bead, so a
#: 1 um non-extruding step cannot split a span.  This is a physical length
#: (the extrusion width), not a raster phase: it does not move with the part.
_FLOAT_JOIN_MM = 0.42
#: Arc-length spacing for support sampling along a move.  It affects sampling
#: density only; run length and connectivity are continuous.
_FLOAT_SAMPLE_MM = 0.5
MAX_VISION_LABELS = 50_000
_MAX_MOVE_SAMPLES = 2000
_MAX_JOB_GEOMETRY_SAMPLES = 5_000_000
#: A first layer that reaches this far past the layer above is a brim.
_BRIM_MIN_MM = 2.0
#: TIGHT_CLEARANCE warns when the obstacle is outside the collision margin but
#: within this distance of it.  Without a band the warning can never fire: the
#: collision test already uses ``pad == safety_margin``, so "not colliding"
#: implies "clearance >= margin" and the old ``clearance < margin`` was empty.
_TIGHT_CLEARANCE_BAND_MM = 2.0
#: The bbox span past which a high-shrink material needs a chamber.
_LARGE_PART_SPAN_MM = 150.0
#: A purge, wipe or park move lives just off the bed, not in another room.  A
#: non-extruding move is only ever excused inside this envelope; anything
#: further out is a real machine-bounds violation.
_PARK_ENVELOPE_MM = 20.0
#: An excursion closer than this to the model's in-bed extent is model
#: geometry crossing the bed edge, not a purge line parked away from the part.
#: The margin is deliberately generous: every millimetre here can only turn a
#: would-be exclusion into a failure, so the error is always towards failing
#: closed.
_HOUSEKEEPING_LINK_MM = 10.0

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

    @property
    def has_location(self) -> bool:
        """True only when every axis is a real number."""

        return self.x_mm is not None and self.y_mm is not None and self.z_mm is not None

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
    #: Persistent vision-label ranges, keyed by finding code, as
    #: ``{code: [[start_layer, end_layer], ...]}``.  Opt-in: ``findings`` is
    #: unchanged, and ``to_dict`` omits this unless asked.
    active_at_layer: dict = field(default_factory=dict)
    #: Digest of the input bytes.  Appended last so the documented positional
    #: field order is preserved.
    input_sha256: str = ""
    observed_layers: list[int] = field(default_factory=list)

    def to_dict(
        self,
        include_grid: bool = False,
        include_trace: bool = False,
        include_vision_labels: bool = False,
    ) -> dict:
        payload = {
            "ok": self.ok,
            "verdict": self.verdict,
            "profile_id": self.profile_id,
            "source_name": self.source_name,
            "input_sha256": self.input_sha256,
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
        if include_vision_labels:
            payload["vision_labels"] = vision_label_manifest(self)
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

    def support_below(
        self, x: float, y: float, radius_cells: int, z_top: float
    ) -> float:
        """Tallest material strictly below ``z_top`` within ``radius_cells``.

        Support is defined by height, never by print order: material at or
        above ``z_top`` is what the span is *above*, not what holds it up.
        Returns ``0.0`` when nothing below is found.
        """

        nx = self.nx
        ny = self.ny
        data = self.data
        ix = int(x / self.res)
        iy = int(y / self.res)
        x0 = max(0, ix - radius_cells)
        x1 = min(nx - 1, ix + radius_cells)
        y0 = max(0, iy - radius_cells)
        y1 = min(ny - 1, iy + radius_cells)
        ceiling = z_top - _SUPPORT_EPS_MM
        best = 0.0
        for row in range(y0, y1 + 1):
            base = row * nx
            for col in range(x0, x1 + 1):
                v = data[base + col]
                if best < v < ceiling:
                    best = v
        return best

    def is_supported(
        self, x: float, y: float, radius_cells: int, z_top: float
    ) -> bool:
        """True when material within ``radius_cells`` holds a span at ``z_top``.

        Support means a cell strictly below ``z_top`` but no more than
        ``_FLOAT_MIN_GAP_MM`` below it.  The scan exits on the first hit, which
        is what keeps long supported spans cheap.
        """

        nx = self.nx
        ny = self.ny
        data = self.data
        ix = int(x / self.res)
        iy = int(y / self.res)
        x0 = max(0, ix - radius_cells)
        x1 = min(nx - 1, ix + radius_cells)
        y0 = max(0, iy - radius_cells)
        y1 = min(ny - 1, iy + radius_cells)
        floor = z_top - _FLOAT_MIN_GAP_MM
        ceiling = z_top - _SUPPORT_EPS_MM
        for row in range(y0, y1 + 1):
            base = row * nx
            for col in range(x0, x1 + 1):
                v = data[base + col]
                if floor < v < ceiling:
                    return True
        return False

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

    def rect_max(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        budget: int = 2048,
        near: tuple[float, float] | None = None,
    ):
        """Return ``(height, x, y)`` of the tallest cell in the box.

        ``near`` is the nozzle position.  When it is given, the returned point
        is the *contacting edge* of the tallest feature: the nearest cell that
        reaches the peak height, refined on the fine grid.  Without it the
        first maximal cell in scan order is returned, which is the legacy
        behaviour and can report a part's far edge.
        """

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
        for cy in range(cy0, cy1 + 1, stride):
            base = cy * cnx
            for cx in range(cx0, cx1 + 1, stride):
                value = coarse[base + cx]
                best = max(best, value)

        best_x = cx0
        best_y = cy0
        if near is not None:
            # Nearest coarse cell that holds the peak, so a wide flat top
            # reports the edge facing the nozzle instead of the far corner.
            nx = near[0] / cres
            ny = near[1] / cres
            best_d = float("inf")
            floor = best - _HEIGHT_EPS_MM
            for cy in range(cy0, cy1 + 1, stride):
                base = cy * cnx
                for cx in range(cx0, cx1 + 1, stride):
                    if coarse[base + cx] < floor:
                        continue
                    dx = cx - nx
                    dy = cy - ny
                    d = dx * dx + dy * dy
                    if d < best_d:
                        best_d = d
                        best_x = cx
                        best_y = cy
        else:
            # Legacy: first cell in scan order that reaches the peak.
            floor = best - _HEIGHT_EPS_MM
            found = False
            for cy in range(cy0, cy1 + 1, stride):
                base = cy * cnx
                for cx in range(cx0, cx1 + 1, stride):
                    if coarse[base + cx] >= floor:
                        best_x = cx
                        best_y = cy
                        found = True
                        break
                if found:
                    break

        point = self._nearest_peak_cell(best_x, best_y, best, near)
        return best, point[0], point[1]

    def _nearest_peak_cell(
        self,
        cx: int,
        cy: int,
        peak: float,
        near: tuple[float, float] | None,
    ) -> tuple[float, float]:
        """Fine-grid point inside coarse cell ``(cx, cy)`` that reaches ``peak``.

        Falls back to the coarse cell centre when the peak is not present at
        fine resolution or no query point was supplied.
        """

        res = self.res
        nx = self.nx
        ny = self.ny
        data = self.data
        ix0 = max(0, int(cx * self.cres / res))
        iy0 = max(0, int(cy * self.cres / res))
        ix1 = min(nx - 1, int((cx + 1) * self.cres / res) - 1)
        iy1 = min(ny - 1, int((cy + 1) * self.cres / res) - 1)
        ix1 = max(ix1, ix0)
        iy1 = max(iy1, iy0)
        floor = peak - _HEIGHT_EPS_MM
        best: tuple[float, float] | None = None
        best_d = float("inf")
        for iy in range(iy0, iy1 + 1):
            base = iy * nx
            for ix in range(ix0, ix1 + 1):
                if data[base + ix] < floor:
                    continue
                if near is None:
                    return ((ix + 0.5) * res, (iy + 0.5) * res)
                dx = (ix + 0.5) * res - near[0]
                dy = (iy + 0.5) * res - near[1]
                d = dx * dx + dy * dy
                if d < best_d:
                    best_d = d
                    best = ((ix + 0.5) * res, (iy + 0.5) * res)
        if best is None:
            return ((cx + 0.5) * self.cres, (cy + 0.5) * self.cres)
        return best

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


def _clip_to_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[float, float] | None:
    """Parametric span of a segment inside a rectangle (Liang-Barsky).

    Used only to measure a model's in-bed extent: a part that crosses the bed
    edge still contributes the part of its path that is inside.
    """

    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        r = q / p
        if p < 0.0:
            if r > t1:
                return None
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return None
            if r < t1:
                t1 = r
    if t0 > t1:
        return None
    return (t0, t1)


def _family(material: str) -> str:
    text = material.upper()
    for name in ("PETG", "PLA", "ABS", "ASA", "TPU", "PC"):
        if name in text:
            return name
    if "NYLON" in text or "PA" in text:
        return "PA"
    return text


def _flow_limit_for(family: str, prof) -> float:
    """Volumetric flow ceiling for one material family on ``prof``."""

    return prof.max_flow_petg_mm3_s if "PETG" in family else prof.max_flow_pla_mm3_s


def _closest_point_on_segment(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> tuple[float, float]:
    dx = x1 - x0
    dy = y1 - y0
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-18:
        return (x0, y0)
    t = ((px - x0) * dx + (py - y0) * dy) / length_sq
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (x0 + t * dx, y0 + t * dy)


def _swept_toolhead_collision(
    hm: "_HeightMap",
    prof,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z: float,
    reach: float,
) -> tuple[float, float, float, float] | None:
    """Worst toolhead collision over the whole XY move, not just its endpoint.

    For every printed cell above ``z``, the nozzle positions that would put
    that cell inside the toolhead envelope form an axis-aligned rectangle.
    The move collides if its segment intersects one of those rectangles.
    This catches a long travel that crosses a tall feature and ends clear of
    it — the legacy endpoint-only check reported that as clear.

    The coarse height map is used only to find candidate 4 mm blocks; every
    hit is confirmed on the fine (1 mm) height map so the reported clearance
    matches the endpoint test to a fraction of a millimetre.
    """

    res = hm.res
    nx = hm.nx
    cres = hm.cres
    cnx = hm.cnx
    cny = hm.cny
    coarse = hm.coarse
    data = hm.data
    pad = prof.safety_margin_mm
    min_x = x0 if x0 <= x1 else x1
    max_x = x1 if x0 <= x1 else x0
    min_y = y0 if y0 <= y1 else y1
    max_y = y1 if y0 <= y1 else y0
    cx0 = max(0, int((min_x - reach) / cres))
    cx1 = min(cnx - 1, int((max_x + reach) / cres))
    cy0 = max(0, int((min_y - reach) / cres))
    cy1 = min(cny - 1, int((max_y + reach) / cres))
    if cx1 < cx0 or cy1 < cy0:
        return None

    best: tuple[float, float, float, float] | None = None
    for cy in range(cy0, cy1 + 1):
        base = cy * cnx
        for cx in range(cx0, cx1 + 1):
            coarse_height = coarse[base + cx]
            if coarse_height - z <= 0.05:
                continue
            # Cheap block-level reject (superset of its fine cells).
            coarse_gap = coarse_height - z
            cxn, cxp, cyn, cyp = prof.directional_clearance_mm(coarse_gap)
            if not math.isfinite(cxn):
                continue
            ox = (cx + 0.5) * cres
            oy = (cy + 0.5) * cres
            slack = pad + cres
            if (
                _clip_to_rect(
                    x0, y0, x1, y1,
                    ox - cxp - slack, oy - cyp - slack,
                    ox + cxn + slack, oy + cyn + slack,
                )
                is None
            ):
                continue
            # Confirm on the fine grid.
            ix0 = max(0, int(cx * cres / res))
            iy0 = max(0, int(cy * cres / res))
            ix1 = min(nx - 1, int((cx + 1) * cres / res) - 1)
            iy1 = min(hm.ny - 1, int((cy + 1) * cres / res) - 1)
            ix1 = max(ix1, ix0)
            iy1 = max(iy1, iy0)
            for iy in range(iy0, iy1 + 1):
                row = iy * nx
                fy = (iy + 0.5) * res
                for ix in range(ix0, ix1 + 1):
                    height = data[row + ix]
                    gap = height - z
                    if gap <= 0.05:
                        continue
                    xn, xp, yn, yp = prof.directional_clearance_mm(gap)
                    if not math.isfinite(xn):
                        continue
                    fx = (ix + 0.5) * res
                    if (
                        _clip_to_rect(
                            x0, y0, x1, y1,
                            fx - xp - pad, fy - yp - pad,
                            fx + xn + pad, fy + yn + pad,
                        )
                        is None
                    ):
                        continue
                    near_x, near_y = _closest_point_on_segment(
                        fx, fy, x0, y0, x1, y1
                    )
                    collides, clearance = prof.collides_directional(
                        fx - near_x, fy - near_y, gap, pad
                    )
                    if not collides:
                        continue
                    if best is None or (gap, -clearance) > (best[0], -best[1]):
                        best = (gap, clearance, fx, fy)
    return best


def _is_bridge_feature(feature: str) -> bool:
    return "bridge" in str(feature).lower()


# ---------------------------------------------------------------------------
# Layer support analysis
# ---------------------------------------------------------------------------


def _group_by_layer(
    indexed_moves,
) -> dict[int, list[tuple[int, object]]]:
    """Layer -> ``(file index, move)`` in file order, non-extruding moves kept.

    Takes ``(index, move)`` pairs so a caller can hand over a structurally
    filtered window (model moves only) while the indices still point at the
    original file order.  Travels are kept because the arc-length parameter has
    to run continuously through them; they deposit nothing and are never
    sampled for support.
    """

    grouped: dict[int, list[tuple[int, object]]] = {}
    for index, mv in indexed_moves:
        grouped.setdefault(mv.layer, []).append((index, mv))
    return grouped


def _layer_float_runs(
    layer_moves,
    hm: _HeightMap,
    res: float,
    contact_cells: int,
    bridge_cells: int,
    *,
    budget: dict | None = None,
) -> list[dict]:
    """Unsupported runs along one layer's deposited path, in continuous space.

    Connectivity and run length are computed from the extrusion geometry, not
    from the height-map raster: consecutive deposited pieces continue the same
    run when the distance between them is at most ``_FLOAT_JOIN_MM`` (one bead
    width), so a 1 um non-extruding step cannot split a span and a wider gap is
    a genuine hole.  Distances are Euclidean, so translating the whole part by
    any offset leaves every decision unchanged; the raster is used only to ask
    whether material exists below a sample, and that map is rebuilt from the
    same coordinates.

    Returns dicts with ``s_start``/``s_end`` (arc length through the layer),
    ``length_mm``, ``gap``, ``bridged``, ``x``/``y``/``z`` (run start) and
    ``index`` (first move of the run).
    """

    runs: list[dict] = []
    current: dict | None = None
    s = 0.0
    previous_end: tuple[float, float] | None = None
    last_point: tuple[float, float] | None = None
    step = max(_FLOAT_SAMPLE_MM, res)

    def close() -> None:
        nonlocal current
        if current is not None:
            runs.append(current)
            current = None

    for index, mv in layer_moves:
        x0, y0, z0 = mv.x0, mv.y0, mv.z0
        x1, y1, z1 = mv.x1, mv.y1, mv.z1
        finite = all(
            math.isfinite(value) for value in (x0, y0, z0, x1, y1, z1)
        )
        if not finite:
            close()
            last_point = None
            previous_end = None
            continue
        if previous_end is not None:
            s += math.hypot(x0 - previous_end[0], y0 - previous_end[1])
        previous_end = (x1, y1)

        length = math.hypot(x1 - x0, y1 - y0)
        # No feature-tag filter here: the caller hands over the structural
        # model window, so a mis-tagged move cannot hide from the physics.
        depositing = (
            mv.extrude_mm > 0.0
            and length > 0.0
            and max(abs(x0), abs(y0), abs(z0), abs(x1), abs(y1), abs(z1)) <= 1e6
        )
        if depositing:
            pad = max(_PARK_ENVELOPE_MM, bridge_cells * res + 2.0)
            span = _clip_to_rect(
                x0, y0, x1, y1,
                -pad, -pad, hm.nx * res + pad, hm.ny * res + pad,
            )
            if span is None:
                close()
                last_point = (x1, y1)
                s += length
                continue
            t0, t1 = span
            sx0 = x0 + (x1 - x0) * t0
            sy0 = y0 + (y1 - y0) * t0
            sx1 = x0 + (x1 - x0) * t1
            sy1 = y0 + (y1 - y0) * t1
            seg_len = math.hypot(sx1 - sx0, sy1 - sy0)
            steps = min(max(1, math.ceil(seg_len / step)), _MAX_MOVE_SAMPLES)
            if budget is not None:
                budget["used"] += steps + 1
                if budget["used"] > budget["limit"]:
                    budget["exceeded"] = True
                    close()
                    break
            dx = sx1 - sx0
            dy = sy1 - sy0
            s_base = s + length * t0
            for k in range(steps + 1):
                t = k / steps
                px = sx0 + dx * t
                py = sy0 + dy * t
                s_at = s_base + seg_len * t

                if k == 0 and last_point is not None:
                    # Only a move boundary can be a break: samples inside one
                    # deposited move are the same bead by construction.
                    gap = math.hypot(px - last_point[0], py - last_point[1])
                    if current is not None and gap > _FLOAT_JOIN_MM:
                        close()

                if hm.is_supported(px, py, contact_cells, z1):
                    close()
                    continue

                gap_mm = z1 - hm.support_below(px, py, bridge_cells, z1)
                bridged = hm.is_supported(px, py, bridge_cells, z1)
                if current is None:
                    current = {
                        "s_start": s_at,
                        "s_end": s_at,
                        "gap": gap_mm,
                        "bridged": bridged,
                        "bridge_feature": _is_bridge_feature(mv.feature_type),
                        "feature": mv.feature_type or "",
                        "x": px,
                        "y": py,
                        "z": z1,
                        "index": index,
                    }
                else:
                    current["s_end"] = s_at
                    current["gap"] = min(current["gap"], gap_mm)
                    current["bridged"] = current["bridged"] and bridged
                    current["bridge_feature"] = (
                        current["bridge_feature"]
                        and _is_bridge_feature(mv.feature_type)
                    )
            last_point = (x1, y1)
        s += length

    close()
    for run in runs:
        run["length_mm"] = run["s_end"] - run["s_start"]
    return runs


def _thin_wall_runs(
    layer_moves,
    res,
    thin_cells,
    step,
    *,
    bed_x_mm: float = 1000.0,
    bed_y_mm: float = 1000.0,
    budget: dict | None = None,
):
    """Thin-wall runs along the deposited path, in continuous coordinates.

    Cell adjacency would merge separate beads across a real gap whenever the
    raster phase happens to put them in neighbouring cells, which makes the
    verdict a function of where the part sits.  Walking the path instead keeps
    the same one-bead join rule as the floating check: a run is a stretch of
    deposited path whose cells are thin, and it survives only a gap narrower
    than ``_FLOAT_JOIN_MM``.
    """

    runs: list[dict] = []
    for _layer, moves in layer_moves.items():
        if budget is not None and budget.get("exceeded"):
            break
        current: dict | None = None
        s = 0.0
        previous_end: tuple[float, float] | None = None
        last_point: tuple[float, float] | None = None
        for _index, mv in moves:
            x0, y0, z0 = mv.x0, mv.y0, mv.z0
            x1, y1, z1 = mv.x1, mv.y1, mv.z1
            if not all(
                math.isfinite(value) for value in (x0, y0, z0, x1, y1, z1)
            ):
                current = None
                previous_end = None
                last_point = None
                continue
            if previous_end is not None:
                s += math.hypot(x0 - previous_end[0], y0 - previous_end[1])
            previous_end = (x1, y1)
            length = math.hypot(x1 - x0, y1 - y0)
            # No feature-tag filter: the caller hands over the structural
            # model window, so a mis-tagged move cannot hide from the physics.
            depositing = (
                mv.extrude_mm > 0.0
                and length > 0.0
                and max(abs(x0), abs(y0), abs(z0), abs(x1), abs(y1), abs(z1)) <= 1e6
            )
            if depositing:
                span = _clip_to_rect(x0, y0, x1, y1, 0.0, 0.0, bed_x_mm, bed_y_mm)
                if span is None:
                    if current is not None:
                        runs.append(current)
                        current = None
                    last_point = (x1, y1)
                    s += length
                    continue
                t0, t1 = span
                sx0 = x0 + (x1 - x0) * t0
                sy0 = y0 + (y1 - y0) * t0
                sx1 = x0 + (x1 - x0) * t1
                sy1 = y0 + (y1 - y0) * t1
                seg_len = math.hypot(sx1 - sx0, sy1 - sy0)
                steps = min(max(1, math.ceil(seg_len / step)), _MAX_MOVE_SAMPLES)
                if budget is not None:
                    budget["used"] += steps + 1
                    if budget["used"] > budget["limit"]:
                        budget["exceeded"] = True
                        if current is not None:
                            runs.append(current)
                            current = None
                        break
                dx = sx1 - sx0
                dy = sy1 - sy0
                s_base = s + length * t0
                for k in range(steps + 1):
                    t = k / steps
                    px = sx0 + dx * t
                    py = sy0 + dy * t
                    s_at = s_base + seg_len * t
                    if k == 0 and last_point is not None:
                        if current is not None and math.hypot(
                            px - last_point[0], py - last_point[1]
                        ) > _FLOAT_JOIN_MM:
                            runs.append(current)
                            current = None
                    cell = (int(px / res), int(py / res))
                    if cell not in thin_cells:
                        if current is not None:
                            runs.append(current)
                            current = None
                        continue
                    if current is None:
                        current = {
                            "s_start": s_at,
                            "s_end": s_at,
                            "x": px,
                            "y": py,
                            "cells": 1,
                            "z": z1,
                        }
                    else:
                        current["s_end"] = s_at
                        current["cells"] += 1
                        current["z"] = max(current["z"], z1)
                last_point = (x1, y1)
            s += length
        if current is not None:
            runs.append(current)
    for run in runs:
        run["length_mm"] = run["s_end"] - run["s_start"]
    return runs


def _top_exposed(
    hm: _HeightMap,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z: float,
) -> bool:
    """True when no cell under this move holds material above ``z``.

    This is the geometric definition of a top surface: the cell's final height
    is the move's own height, so the move is what the nozzle left visible.
    A ``;TYPE:`` comment is never consulted.
    """

    samples = (
        (x0, y0),
        (x0 + (x1 - x0) * 0.25, y0 + (y1 - y0) * 0.25),
        (x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5),
        (x0 + (x1 - x0) * 0.75, y0 + (y1 - y0) * 0.75),
        (x1, y1),
    )
    ceiling = z + _TOP_EXPOSED_TOL_MM
    for px, py in samples:
        if hm.get_xy(px, py) <= ceiling:
            return True
    return False


def _brim_from_layer_bbox(layer_bbox: dict[int, list[float]]) -> bool | None:
    """True/False when two layers can be compared, ``None`` when they cannot.

    A brim is a first-layer flange that reaches past the body above it, so the
    measurement needs no ``;TYPE:`` label and a renamed comment cannot silence
    a corner-warp warning.
    """

    if len(layer_bbox) < 2:
        return None
    first_two = sorted(layer_bbox)[:2]
    base = layer_bbox[first_two[0]]
    body = layer_bbox[first_two[1]]
    extension = max(
        body[0] - base[0],
        body[1] - base[1],
        base[2] - body[2],
        base[3] - body[3],
    )
    return extension >= _BRIM_MIN_MM - 1e-9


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
    flow_limit = _flow_limit_for(primary_family, prof)
    max_tool = max((mv.tool for mv in moves), default=0)
    flow_limit_by_tool: list[float] = []
    material_by_tool: list[str] = []
    for tool_index in range(max(1, max_tool + 1)):
        material = materials[tool_index] if tool_index < len(materials) else primary
        material_by_tool.append(material)
        flow_limit_by_tool.append(_flow_limit_for(_family(material), prof))
    top_limit = (
        _TOP_SKIN_LIMIT_DARK_MM_S if dark_filament else _TOP_SKIN_LIMIT_MM_S
    )

    hm = _HeightMap(prof.bed_x_mm, prof.bed_y_mm, res)
    bx0, by0, bx1, by1 = prof.usable_bounds_xy()

    # ---- machine housekeeping versus model geometry ----------------------
    # A purge, prime, wipe or park move is not a model violation.  The model
    # extent is the 3MF object bounds when the archive carried usable ones,
    # otherwise the bounding box of the extrudes that land inside the usable
    # bed (segments clipped to the bed, so a part crossing the edge still
    # contributes its in-bed portion).  Only an excursion outside that extent
    # by more than _HOUSEKEEPING_LINK_MM is excluded; anything closer is model
    # geometry and stays a violation.
    _HOUSEKEEPING_WORDS = ("prime tower", "flush", "wipe")
    model_bounds = parsed.model_bounds_xy
    _ext_x0 = _ext_y0 = float("inf")
    _ext_x1 = _ext_y1 = float("-inf")
    for _mv in moves:
        if _mv.extrude_mm <= 0.0 or _mv.feature_type in ("Start", "End"):
            continue
        if not all(
            math.isfinite(v) for v in (_mv.x0, _mv.y0, _mv.x1, _mv.y1)
        ):
            continue
        _points = ((_mv.x1, _mv.y1), (_mv.x0, _mv.y0))
        if not (
            bx0 - 0.05 <= _mv.x1 <= bx1 + 0.05
            and by0 - 0.05 <= _mv.y1 <= by1 + 0.05
        ):
            _points = ()
            _span = _clip_to_rect(
                _mv.x0, _mv.y0, _mv.x1, _mv.y1, bx0, by0, bx1, by1
            )
            if _span is not None:
                _t0, _t1 = _span
                _dx = _mv.x1 - _mv.x0
                _dy = _mv.y1 - _mv.y0
                _points = (
                    (_mv.x0 + _dx * _t0, _mv.y0 + _dy * _t0),
                    (_mv.x0 + _dx * _t1, _mv.y0 + _dy * _t1),
                )
        for _px, _py in _points:
            _ext_x0 = min(_ext_x0, _px)
            _ext_y0 = min(_ext_y0, _py)
            _ext_x1 = max(_ext_x1, _px)
            _ext_y1 = max(_ext_y1, _py)
    _derived = (
        (_ext_x0, _ext_y0, _ext_x1, _ext_y1) if _ext_x0 <= _ext_x1 else None
    )
    if model_bounds is not None and _derived is not None:
        # A slicer may arrange a plate after export, so archive coordinates and
        # G-code coordinates can disagree.  Trust the archive only when the
        # in-bed path actually lies inside it; otherwise the G-code wins.
        _link = _HOUSEKEEPING_LINK_MM
        if not (
            model_bounds[0] - _link <= _derived[0]
            and model_bounds[1] - _link <= _derived[1]
            and _derived[2] <= model_bounds[2] + _link
            and _derived[3] <= model_bounds[3] + _link
        ):
            model_bounds = _derived
    if model_bounds is None:
        model_bounds = _derived

    # ---- structural Start/End window --------------------------------------
    # A comment must never decide which physics runs, so model membership is
    # positional in the move stream, not a feature tag: the model is the run
    # from the first to the last extrusion whose segment touches the usable
    # bed.  Everything outside that window is machine start or end by
    # construction, whatever a marker says.  If no extrusion touches the bed
    # the whole file is treated as model, so an out-of-bed part still fails.
    # The part's area comes from the layers above the first, so a lead-in
    # prime line lying at the plate edge on the first layer cannot define the
    # part; a single-layer plate has no upper layers, so nothing is excluded.
    extrusion_layers = sorted(
        {
            mv.layer
            for mv in moves
            if mv.extrude_mm > 0.0 and math.isfinite(mv.x1) and math.isfinite(mv.y1)
        }
    )
    upper_bounds: tuple[float, float, float, float] | None = None
    if len(extrusion_layers) > 1:
        first_layer = extrusion_layers[0]
        ux0 = uy0 = float("inf")
        ux1 = uy1 = float("-inf")
        for mv in moves:
            if mv.layer <= first_layer or mv.extrude_mm <= 0.0:
                continue
            if not (math.isfinite(mv.x1) and math.isfinite(mv.y1)):
                continue
            ux0 = min(ux0, mv.x1)
            uy0 = min(uy0, mv.y1)
            ux1 = max(ux1, mv.x1)
            uy1 = max(uy1, mv.y1)
        if ux0 <= ux1:
            upper_bounds = (ux0, uy0, ux1, uy1)

    def in_part_area(x: float, y: float) -> bool:
        if upper_bounds is None:
            return True
        margin = _HOUSEKEEPING_LINK_MM
        return (
            upper_bounds[0] - margin <= x <= upper_bounds[2] + margin
            and upper_bounds[1] - margin <= y <= upper_bounds[3] + margin
        )

    first_model_index: int | None = None
    last_model_index: int | None = None
    for index, mv in enumerate(moves):
        if mv.extrude_mm <= 0.0:
            continue
        if not all(
            math.isfinite(value) for value in (mv.x0, mv.y0, mv.x1, mv.y1)
        ):
            continue
        if (
            _clip_to_rect(
                mv.x0, mv.y0, mv.x1, mv.y1, bx0, by0, bx1, by1
            )
            is None
        ):
            continue
        if not (in_part_area(mv.x1, mv.y1) or in_part_area(mv.x0, mv.y0)):
            continue
        if first_model_index is None:
            first_model_index = index
        last_model_index = index
    if first_model_index is None:
        first_model_index, last_model_index = 0, len(moves) - 1

    housekeeping_log: list[dict] = []
    housekeeping_counts: dict[str, int] = {}
    housekeeping_total = 0

    def within_travel_envelope(x: float, y: float, z: float) -> bool:
        """True when a point is on the machine, not in impossible territory."""

        margin = _PARK_ENVELOPE_MM
        return (
            -margin <= x <= prof.bed_x_mm + margin
            and -margin <= y <= prof.bed_y_mm + margin
            and -0.5 <= z <= prof.usable_z_mm + 0.05
        )

    def housekeeping_reason(
        x: float, y: float, feature: str, segment_in_bed: bool
    ) -> str | None:
        """Why this move is machine housekeeping, or ``None`` for model geometry.

        Geometric criteria are authoritative: any segment touching the usable
        bed or within ``_HOUSEKEEPING_LINK_MM`` of ``model_bounds`` is NEVER
        excused regardless of file comments.  Feature text is descriptive only.
        """

        if segment_in_bed:
            return None
        if model_bounds is None:
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        link = _HOUSEKEEPING_LINK_MM
        if (
            model_bounds[0] - link <= x <= model_bounds[2] + link
            and model_bounds[1] - link <= y <= model_bounds[3] + link
        ):
            return None
        text = feature.lower()
        for word in _HOUSEKEEPING_WORDS:
            if word in text:
                return word
        return "outside_model_extent"

    def outside_bed(x: float, y: float, z: float, extruding: bool) -> bool:
        """True when a point is outside the usable area or the machine bounds."""

        usable = extruding and (
            x < bx0 - 0.05
            or x > bx1 + 0.05
            or y < by0 - 0.05
            or y > by1 + 0.05
            or z > prof.usable_z_mm + 0.05
        )
        machine = (
            x < -5.0
            or x > prof.bed_x_mm + 5.0
            or y < -5.0
            or y > prof.bed_y_mm + 5.0
            or z < -0.5
            or z > prof.usable_z_mm + 0.05
        )
        return usable or machine

    def record_housekeeping(
        code: str, x: float, y: float, z: float, layer: int, reason: str
    ) -> None:
        nonlocal housekeeping_total
        housekeeping_total += 1
        housekeeping_counts[reason] = housekeeping_counts.get(reason, 0) + 1
        if len(housekeeping_log) < 20:
            housekeeping_log.append(
                {
                    "code": code,
                    "layer": int(layer),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "z": round(z, 2),
                    "reason": reason,
                }
            )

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
    #: Last layer that extruded inside each coarse XY cell.  Used only to end a
    #: persistent vision label, never to decide a finding.
    cell_last_layer: dict[tuple[int, int], int] = {}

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
    current_layer = -2  # sentinel: the first move always opens its layer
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
    any_bbox_x0 = float("inf")
    any_bbox_y0 = float("inf")
    any_bbox_x1 = float("-inf")
    any_bbox_y1 = float("-inf")
    model_x0 = float("inf")
    model_y0 = float("inf")
    model_x1 = float("-inf")
    model_y1 = float("-inf")
    pt_x0 = float("inf")
    pt_y0 = float("inf")
    pt_x1 = float("-inf")
    pt_y1 = float("-inf")
    tool_swaps = 0

    total_filament = 0.0
    extrude_moves = 0
    travel_moves = 0
    max_flow = 0.0
    max_speed = 0.0
    layer_moves = _group_by_layer(
        [
            (index, mv)
            for index, mv in enumerate(moves)
            if first_model_index <= index <= last_model_index
        ]
    )
    resolved_layers: set[int] = set()
    top_candidates: list[tuple[int, int, float, float, float, float, float, float]] = []
    contact_cells = max(1, round(_CONTACT_RADIUS_MM / res))
    bridge_cells = max(contact_cells, round(_BRIDGE_RADIUS_MM / res))

    def resolve_layer(target_layer: int) -> None:
        """Charge one layer's unsupported cells against material below.

        Called when the layer starts, so the height map holds only earlier
        layers.  Coverage is per height-map cell and connectivity is cell
        adjacency, so no subdivision of the same deposited path - colinear
        chords, offset chunks, 1 um non-extruding steps - can change the
        cells, the run length or the verdict.
        """

        if target_layer in resolved_layers:
            return
        resolved_layers.add(target_layer)
        for run in _layer_float_runs(
            layer_moves.get(target_layer, ()),
            hm,
            res,
            contact_cells,
            bridge_cells,
            budget=geometry_budget,
        ):
            if run["length_mm"] < _FLOAT_MIN_RUN_MM:
                continue
            if run["bridged"]:
                continue
            # A slice-tagged bridge is a designed span, not an accident.  A
            # long run (over 16 mm) still fails as an unsupported extrusion.
            if (
                run.get("bridge_feature")
                and run["length_mm"] <= _MAX_BRIDGE_SPAN_MM
            ):
                continue
            add(
                "FLOATING_EXTRUSION",
                "FAIL",
                target_layer,
                run["x"],
                run["y"],
                run["z"],
                "Material is extruded in mid-air with no support below.",
                "Enable supports, add a support blocker, or orient the "
                "model so this span is shorter than 4 mm.",
                {
                    "run_mm": round(run["length_mm"], 2),
                    "gap_mm": round(run["gap"], 2),
                    "span_start_mm": round(run["s_start"], 2),
                    "feature": run.get("feature", ""),
                },
                run["index"],
            )

    geometry_budget = {"used": 0, "limit": _MAX_JOB_GEOMETRY_SAMPLES, "exceeded": False}
    feature_lower: dict[str, str] = {}
    layer_started: set[int] = set()
    layer_bbox: dict[int, list[float]] = {}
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
        is_model = first_model_index <= index <= last_model_index

        if layer != current_layer:
            if current_layer >= 0:
                layer_times[current_layer] = layer_acc
            layer_acc = 0.0
            current_layer = layer
            resolve_layer(layer)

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
            tool_swaps += 1
            flag(index, "SWAP", "TOOL_SWAP")
            prev_tool = mv.tool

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

        if not is_model:
            if not within_travel_envelope(float(x1), float(y1), float(z1)):
                add(
                    "OUT_OF_BOUNDS",
                    "FAIL",
                    layer,
                    x1,
                    y1,
                    z1,
                    "Move outside the safe machine travel envelope.",
                    "Remove out-of-envelope coordinates from start/end G-code.",
                    {"x": round(x1, 2), "y": round(y1, 2), "z": round(z1, 2)},
                    index,
                )
                continue
            _touches_bed = (
                _clip_to_rect(float(x0), float(y0), float(x1), float(y1), bx0, by0, bx1, by1)
                is not None
            )
            _sweeps_printed = (
                global_max_z > 0.5
                and z1 < global_max_z - 0.5
                and (
                    abs(dx) > 1e-9
                    or abs(dy) > 1e-9
                    or z1 < z0 - 1e-6
                )
                and _touches_bed
            )
            if not ((is_extrude and _touches_bed) or _sweeps_printed):
                if outside_bed(float(x1), float(y1), float(z1), is_extrude):
                    record_housekeeping(
                        "OUT_OF_BOUNDS",
                        float(x1),
                        float(y1),
                        float(z1),
                        layer,
                        "start_end_block",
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
            if x1 < any_bbox_x0:
                any_bbox_x0 = x1
            if x1 > any_bbox_x1:
                any_bbox_x1 = x1
            if y1 < any_bbox_y0:
                any_bbox_y0 = y1
            if y1 > any_bbox_y1:
                any_bbox_y1 = y1
            if is_model:
                if x1 < bbox_x0:
                    bbox_x0 = x1
                if x1 > bbox_x1:
                    bbox_x1 = x1
                if y1 < bbox_y0:
                    bbox_y0 = y1
                if y1 > bbox_y1:
                    bbox_y1 = y1
            if (dx * dx + dy * dy) > 1e-6:
                feat_low = feature_lower.get(mv.feature_type)
                if feat_low is None:
                    feat_low = mv.feature_type.lower()
                    feature_lower[mv.feature_type] = feat_low
                if "prime tower" in feat_low or "wipe tower" in feat_low:
                    if x1 < pt_x0:
                        pt_x0 = x1
                    if x1 > pt_x1:
                        pt_x1 = x1
                    if y1 < pt_y0:
                        pt_y0 = y1
                    if y1 > pt_y1:
                        pt_y1 = y1
                elif is_model and "brim" not in feat_low:
                    if x1 < model_x0:
                        model_x0 = x1
                    if x1 > model_x1:
                        model_x1 = x1
                    if y1 < model_y0:
                        model_y0 = y1
                    if y1 > model_y1:
                        model_y1 = y1
            if z1 > layer_top_z.get(layer, 0.0):
                layer_top_z[layer] = z1
            if is_model:
                box = layer_bbox.get(layer)
                if box is None:
                    layer_bbox[layer] = [x1, y1, x1, y1]
                else:
                    if x1 < box[0]:
                        box[0] = x1
                    if y1 < box[1]:
                        box[1] = y1
                    if x1 > box[2]:
                        box[2] = x1
                    if y1 > box[3]:
                        box[3] = y1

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
        housekeeping_move = False
        if out_of_usable_extrude or out_of_machine_move:
            if not within_travel_envelope(float(x1), float(y1), float(z1)):
                _reason = None
            elif not is_extrude:
                # Nothing is deposited inside the machine envelope, so this
                # cannot be model geometry outside the bed: it is a park.
                _reason = "non_extruding_park"
            else:
                _segment_in_bed = (
                    _clip_to_rect(
                        float(x0), float(y0), float(x1), float(y1),
                        bx0, by0, bx1, by1,
                    )
                    is not None
                )
                _reason = housekeeping_reason(
                    float(x1), float(y1), mv.feature_type, _segment_in_bed
                )
            if _reason is not None:
                housekeeping_move = True
                record_housekeeping(
                    "OUT_OF_BOUNDS", float(x1), float(y1), float(z1), layer, _reason
                )
            else:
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
                        "bounds": [
                            round(bx0, 2),
                            round(by0, 2),
                            round(bx1, 2),
                            round(by1, 2),
                        ],
                    },
                    index,
                )

        # -- 1. swept-volume collision ------------------------------------
        # The height map is tested across the whole moved segment, not just
        # its endpoint, so a long travel cannot jump over a tall feature.
        # Pure Z descents at a fixed XY are also tested: a G1 Z below the
        # local printed top drives the toolhead into material (the old
        # "Z-only is inert" rule let an absolute park/plunge pass silently).
        if (
            not housekeeping_move
            and z1 < global_max_z - 0.5
            and (abs(dx) > 1e-9 or abs(dy) > 1e-9)
        ):
            collision_checks += 1
            peak, px, py = hm.rect_max(
                min(x0, x1) - reach,
                min(y0, y1) - reach,
                max(x0, x1) + reach,
                max(y0, y1) + reach,
                near=(x1, y1),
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
                    swept = _swept_toolhead_collision(
                        hm, prof, x0, y0, x1, y1, z1, reach
                    )
                    if swept is not None:
                        gap_hit, clearance, hit_x, hit_y = swept
                        if clearance < min_clearance:
                            min_clearance = clearance
                        add(
                            "COLLISION_TOOLHEAD",
                            "FAIL",
                            layer,
                            hit_x,
                            hit_y,
                            z1,
                            "The toolhead envelope intersects printed material.",
                            "Add a Z hop, reorder the print, or clear the "
                            "toolhead path around this feature.",
                            {
                                "clearance_mm": round(clearance, 2),
                                "gap_mm": round(gap_hit, 2),
                            },
                            index,
                        )
                    else:
                        # Fall back to the endpoint contact point for the
                        # warning band (and for a peak the sweep did not hit).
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
                        elif (
                            clearance
                            < prof.safety_margin_mm + _TIGHT_CLEARANCE_BAND_MM
                        ):
                            add(
                                "TIGHT_CLEARANCE",
                                "WARN",
                                layer,
                                px,
                                py,
                                z1,
                                "Toolhead clearance is inside the warning band above "
                                "the safety margin.",
                                "Raise the safety margin or reduce the duct reach "
                                "in the profile for this machine.",
                                {
                                    "clearance_mm": round(clearance, 2),
                                    "margin_mm": prof.safety_margin_mm,
                                    "band_mm": _TIGHT_CLEARANCE_BAND_MM,
                                },
                                index,
                            )
        elif (
            not housekeeping_move
            and z1 < global_max_z - 0.5
            and z1 < z0 - 1e-6
            and abs(dx) <= 1e-9
            and abs(dy) <= 1e-9
        ):
            collision_checks += 1
            peak, px, py = hm.rect_max(
                x1 - reach,
                y1 - reach,
                x1 + reach,
                y1 + reach,
                near=(x1, y1),
            )
            gap = peak - z1
            if gap > 0.05:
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
                        "Vertical descent drives the toolhead into already "
                        "printed material.",
                        "Never lower Z over a finished part: raise clear, move "
                        "away, then lower (G91 relative lift before any park).",
                        {
                            "clearance_mm": round(clearance, 2),
                            "gap_mm": round(gap, 2),
                            "descent_mm": round(z0 - z1, 2),
                        },
                        index,
                    )

        # -- 2. floating / unsupported extrusion --------------------------
        # Charged per height-map cell by resolve_layer(), not per move and not
        # per height-map cell by resolve_layer(); see _layer_float_runs.  Nothing is measured
        # here because support must be read before this layer is rastered.

        # -- 3. top surface ripple ----------------------------------------
        # Exposure is decided after the whole file is rastered: a cell is a top
        # surface when nothing is extruded above it.  Speed is the only input
        # needed now, so collect candidates and resolve them at the end.
        if (
            is_extrude
            and speed > top_limit
            and len(top_candidates) < _TOP_CANDIDATE_CAP
        ):
            top_candidates.append((index, layer, x0, y0, x1, y1, z1, speed))

        if is_extrude:
            feature_text = feature_lower.get(mv.feature_type)
            if feature_text is None:
                feature_text = mv.feature_type.lower()
                feature_lower[mv.feature_type] = feature_text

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
                if 0 <= mv.tool < len(flow_limit_by_tool):
                    limit_here = flow_limit_by_tool[mv.tool]
                    material_here = material_by_tool[mv.tool]
                else:
                    limit_here = flow_limit
                    material_here = primary
                if flow > limit_here:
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
                            "limit_mm3_s": limit_here,
                            "material": material_here,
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
            # Cheap occupancy index for vision-label persistence only.  Both
            # endpoints are stamped; a 4 mm cell is smaller than the smallest
            # persistence radius, so endpoint sampling cannot miss a part.
            for cx, cy in (
                (int(x0 / _PERSIST_CELL_MM), int(y0 / _PERSIST_CELL_MM)),
                (int(x1 / _PERSIST_CELL_MM), int(y1 / _PERSIST_CELL_MM)),
            ):
                previous = cell_last_layer.get((cx, cy))
                if previous is None or layer > previous:
                    cell_last_layer[(cx, cy)] = layer

    if current_layer >= 0:
        layer_times[current_layer] = layer_acc

    # ---- 2. floating / unsupported extrusion (post-pass) -------------------
    # Every span of every layer has been charged exactly once, when its layer
    # started, against material strictly below it.

    # ---- 3. top surface ripple (post-pass) --------------------------------
    # The height map is final here, so "nothing above this cell" is decidable.
    for index, layer, cx0, cy0, cx1, cy1, cz, cand_speed in top_candidates:
        if _top_exposed(hm, cx0, cy0, cx1, cy1, cz):
            add(
                "TOP_SKIN_RIPPLE",
                "WARN",
                layer,
                cx1,
                cy1,
                cz,
                "Top surface printed above the ripple-free speed.",
                "Slow top surfaces to 90-100 mm/s or lower the flow for "
                "the top layer.",
                {
                    "speed_mm_s": round(cand_speed, 2),
                    "limit": top_limit,
                    "exposure": "geometric",
                },
                index,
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

    # A brim is geometry only: the first layer's footprint extends past the
    # next layer's.  The comment hint is deliberately ignored, because a
    # ";TYPE:Brim" line would otherwise suppress CORNER_WARP_RISK and change a
    # verdict.  One layer cannot answer, so it answers "no brim".
    geometric_brim = _brim_from_layer_bbox(layer_bbox)
    has_brim = bool(geometric_brim)

    if not (bbox_x1 > bbox_x0 and bbox_y1 > bbox_y0) and (
        any_bbox_x1 > any_bbox_x0 and any_bbox_y1 > any_bbox_y0
    ):
        bbox_x0, bbox_y0, bbox_x1, bbox_y1 = (
            any_bbox_x0,
            any_bbox_y0,
            any_bbox_x1,
            any_bbox_y1,
        )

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
        thin_runs = _thin_wall_runs(
            layer_moves,
            hm_res,
            thin_set,
            max(_FLOAT_SAMPLE_MM, hm_res),
            bed_x_mm=prof.bed_x_mm,
            bed_y_mm=prof.bed_y_mm,
            budget=geometry_budget,
        )
        long_runs = [run for run in thin_runs if run["length_mm"] >= 10.0]
        if long_runs:
            best = max(long_runs, key=lambda run: run["length_mm"])
            add(
                "THIN_TALL_WALL_COLLAPSE",
                "WARN",
                0,
                best["x"],
                best["y"],
                best["z"],
                "Tall unsupported perimeter fin risks buckling or nozzle knock-over.",
                "Eliminate sharp height drops around outer perimeters or use a full solid base skirt.",
                {
                    "thin_cells": len(thin_set),
                    "longest_run_cells": best["cells"],
                    "longest_run_mm": round(best["length_mm"], 2),
                    "runs_ge_10": len(long_runs),
                    "max_wall_z_mm": round(best["z"], 2),
                },
                None,
            )

    if geometry_budget["exceeded"]:
        add(
            "GEOMETRY_BUDGET_EXCEEDED",
            "FAIL",
            0,
            None,
            None,
            None,
            "Toolpath geometry exceeded the simulator sampling budget.",
            "Inspect the job for extreme coordinates or excessive micro-segments.",
            {"samples_used": geometry_budget["used"], "limit": geometry_budget["limit"]},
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
    #
    # Decided in round 2: this is conditional on part span for every
    # high-shrink family.  An unconditional ABS warning made every ABS plate
    # inadmissible under a strict ceiling, which is not a printability fact:
    # a small ABS part is printed without a chamber all the time.  The same
    # 150 mm span that governs PETG now governs ABS/ASA/PC/PA.

    warp_materials = ("ABS", "ASA", "PC", "PA")
    if (
        (primary_family in warp_materials or primary_family == "PETG")
        and bbox_x1 > bbox_x0
        and bbox_y1 > bbox_y0
    ):
        width = bbox_x1 - bbox_x0
        depth = bbox_y1 - bbox_y0
        if width > _LARGE_PART_SPAN_MM or depth > _LARGE_PART_SPAN_MM:
            if primary_family == "PETG":
                message = "Large PETG part is prone to corner lift."
                suggestion = (
                    "Add a brim and keep the chamber above 25 C for the whole "
                    "print."
                )
            else:
                message = (
                    f"Large {primary_family} part shrinks while cooling and "
                    "needs a stable chamber."
                )
                suggestion = (
                    "Use an enclosure and let the chamber soak before the "
                    "first layer."
                )
            add(
                "CHAMBER_WARP_RISK",
                "WARN",
                0,
                (bbox_x0 + bbox_x1) / 2.0,
                (bbox_y0 + bbox_y1) / 2.0,
                height,
                message,
                suggestion,
                {
                    "material": primary_family,
                    "width_mm": round(width, 2),
                    "depth_mm": round(depth, 2),
                    "span_limit_mm": _LARGE_PART_SPAN_MM,
                },
                None,
            )

    # ---- 6. purge and retraction health ---------------------------------

    purge_total = 0.0
    known_swaps = 0
    unknown_swaps = 0
    for event in (() if prof.independent_toolheads else parsed.flush_events):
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

    # ---- 9. 3mf prime-tower overlap and slicer settings drift -----------

    archive_meta = parsed.metadata.get("archive_meta")
    if isinstance(archive_meta, dict):
        fil_cols = archive_meta.get("filament_colour")
        is_multicolor = (
            (isinstance(fil_cols, list) and len(fil_cols) > 1)
            or len(materials) > 1
            or tool_swaps > 0
        )

        def _parse_first_float(val: object) -> float | None:
            raw = val[0] if isinstance(val, list) and val else val
            if raw is None:
                return None
            try:
                num = float(str(raw).strip())
            except (TypeError, ValueError):
                return None
            return num if math.isfinite(num) else None

        def _rect_overlap(
            ax0: float, ay0: float, ax1: float, ay1: float,
            bx0: float, by0: float, bx1: float, by1: float,
        ) -> tuple[float, float, float, float] | None:
            ox0 = max(ax0, bx0)
            oy0 = max(ay0, by0)
            ox1 = min(ax1, bx1)
            oy1 = min(ay1, by1)
            if (ox1 - ox0) > 0.5 and (oy1 - oy0) > 0.5:
                return (ox0, oy0, ox1, oy1)
            return None

        if is_multicolor and model_x1 > model_x0 and model_y1 > model_y0:
            tower_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
            wx = _parse_first_float(archive_meta.get("wipe_tower_x"))
            wy = _parse_first_float(archive_meta.get("wipe_tower_y"))
            if wx is not None and wy is not None:
                tw_raw = _parse_first_float(archive_meta.get("prime_tower_width"))
                tw = max(8.0, tw_raw if tw_raw is not None else 35.0)
                tower_boxes.append(("configured", (wx, wy, wx + tw, wy + tw)))
            if pt_x1 > pt_x0 and pt_y1 > pt_y0:
                tower_boxes.append(("gcode", (pt_x0, pt_y0, pt_x1, pt_y1)))

            for source_tag, (tx0, ty0, tx1, ty1) in tower_boxes:
                ov = _rect_overlap(tx0, ty0, tx1, ty1, model_x0, model_y0, model_x1, model_y1)
                if ov is not None:
                    ox0, oy0, ox1, oy1 = ov
                    add(
                        "PRIME_TOWER_OVERLAP",
                        "FAIL",
                        0,
                        (ox0 + ox1) / 2.0,
                        (oy0 + oy1) / 2.0,
                        0.2,
                        "Prime tower footprint overlaps the printed model.",
                        "Move wipe_tower_x/wipe_tower_y outside the model and persist enable_prime_tower in different_settings_to_system.",
                        {
                            "source": source_tag,
                            "enable_prime_tower": archive_meta.get("enable_prime_tower"),
                            "tower_bbox": [round(tx0, 2), round(ty0, 2), round(tx1, 2), round(ty1, 2)],
                            "model_bbox": [round(model_x0, 2), round(model_y0, 2), round(model_x1, 2), round(model_y1, 2)],
                            "overlap_mm2": round((ox1 - ox0) * (oy1 - oy0), 1),
                        },
                        None,
                    )
                    break

        drift_issues: list[str] = []
        drift_metrics: dict[str, object] = {}

        ept_val = archive_meta.get("enable_prime_tower", "1")
        if isinstance(ept_val, list):
            ept_val = ept_val[0] if ept_val else "1"
        ept_raw = str(ept_val).strip().lower()
        diff_list = archive_meta.get("different_settings_to_system")
        diff_0 = str(diff_list[0]) if isinstance(diff_list, list) and diff_list else ""
        diff_tokens = {tok.strip() for tok in diff_0.split(";") if tok.strip()}
        if (
            is_multicolor
            and prof.requires_prime_tower
            and ept_raw in ("0", "false")
            and "enable_prime_tower" not in diff_tokens
        ):
            drift_issues.append(
                "enable_prime_tower is disabled without being listed in different_settings_to_system"
            )
            drift_metrics["enable_prime_tower"] = archive_meta.get("enable_prime_tower")
            drift_metrics["different_settings_to_system_0"] = diff_0

        if (
            is_multicolor
            and prof.requires_prime_tower
            and tool_swaps > 0
            and ept_raw in ("1", "true")
            and pt_x1 <= pt_x0
        ):
            drift_issues.append(
                "enable_prime_tower is enabled for a multi-tool print without prime-tower moves in G-code"
            )
            drift_metrics["enable_prime_tower"] = archive_meta.get("enable_prime_tower")
            drift_metrics["tool_swaps"] = tool_swaps

        if drift_issues:
            add(
                "SLICER_PROJECT_SETTINGS_DRIFT",
                "FAIL",
                0,
                None,
                None,
                None,
                "; ".join(drift_issues) + ".",
                "Persist overrides in different_settings_to_system[0] or switch print_settings_id to a user preset.",
                drift_metrics,
                None,
            )

    if total_moves == 0:
        add(
            "NO_MOVES",
            "FAIL",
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

    # ---- persistent vision labels (opt-in structure, findings untouched) ---
    last_printed_layer = max(
        cell_last_layer.values(),
        default=max((finding.layer for finding in findings), default=0),
    )
    active_labels = _active_at_layer_ranges(
        findings, cell_last_layer, last_printed_layer
    )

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
        "housekeeping": {
            "count": housekeeping_total,
            "by_reason": dict(sorted(housekeeping_counts.items())),
            "excluded": housekeeping_log,
        },
        "warnings": list(parsed.warnings),
    }

    return SimulationResult(
        ok=verdict != "FAIL",
        verdict=verdict,
        profile_id=prof.id,
        source_name=parsed.source_name,
        input_sha256=getattr(parsed, "source_sha256", "") or "",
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
        active_at_layer=active_labels,
        observed_layers=sorted({mv.layer for mv in moves if mv.layer >= 0}),
    )


def _active_at_layer_ranges(
    findings: list[Finding],
    cell_last_layer: dict[tuple[int, int], int],
    last_printed_layer: int,
) -> dict[str, list[list[int]]]:
    """Return ``{code: [[start, end], ...]}`` for every camera-visible defect.

    This never mutates ``findings``.  It answers a different question: for each
    layer a defect is still visible, not only the layer that first reported it.
    Codes outside :data:`CAMERA_VISIBLE_CODES` are skipped, so the structure can
    never carry a label the camera cannot see.
    """

    if last_printed_layer < 0:
        last_printed_layer = 0

    radius_cells = {
        code: max(1, round(radius / _PERSIST_CELL_MM))
        for code, radius in (
            (code, _PERSIST_RADIUS_BY_CODE.get(code, _PERSIST_RADIUS_MM))
            for code in CAMERA_VISIBLE_CODES
        )
    }

    spans: dict[str, list[list[int]]] = {}
    for finding in findings:
        code = finding.code
        if code not in CAMERA_VISIBLE_CODES:
            continue
        policy = _PERSISTENCE_POLICY.get(code, "layer")
        start = max(0, int(finding.layer))
        if policy == "layer":
            end = start
        elif policy == "plate":
            end = max(start, last_printed_layer)
        else:  # geometry
            end = start
            if finding.x_mm is not None and finding.y_mm is not None:
                cx = int(finding.x_mm / _PERSIST_CELL_MM)
                cy = int(finding.y_mm / _PERSIST_CELL_MM)
                reach = radius_cells[code]
                for ox in range(-reach, reach + 1):
                    for oy in range(-reach, reach + 1):
                        cell_end = cell_last_layer.get((cx + ox, cy + oy))
                        if cell_end is not None and cell_end > end:
                            end = cell_end
            else:
                end = max(start, last_printed_layer)
        if end < start:
            end = start
        spans.setdefault(code, []).append([start, end])

    merged: dict[str, list[list[int]]] = {}
    for code, ranges in spans.items():
        ranges.sort()
        joined: list[list[int]] = []
        for start, end in ranges:
            if joined and start <= joined[-1][1] + 1:
                joined[-1][1] = max(joined[-1][1], end)
            else:
                joined.append([start, end])
        merged[code] = joined
    return dict(sorted(merged.items()))


def active_at_layer_ranges(result: SimulationResult) -> dict[str, list[list[int]]]:
    """Public accessor for the persistent ranges of one simulation result."""

    return {code: [list(pair) for pair in ranges] for code, ranges in result.active_at_layer.items()}


def emit_vision_label(
    code: str,
    layer: int,
    *,
    origin_layer: int | None = None,
    severity: str = "",
    x_mm: float | None = None,
    y_mm: float | None = None,
    z_mm: float | None = None,
) -> dict:
    """Build one vision label, or refuse when ``code`` has no camera signature.

    The refusal is the point: thirteen of nineteen codes must never reach a
    training set, so an ineligible code raises instead of returning a quietly
    unusable label.
    """

    if code not in CAMERA_VISIBLE_CODES:
        reason = _VISION_REFUSAL_REASON.get(code, _UNDECLARED_REFUSAL_REASON)
        raise VisionLabelRefused(f"{code} cannot emit a vision label: {reason}")

    origin = int(layer if origin_layer is None else origin_layer)
    return {
        "code": code,
        "layer": int(layer),
        "origin_layer": origin,
        "persisted": int(layer) != origin,
        "severity": severity,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
    }


def vision_labels(
    result: SimulationResult, *, max_labels: int = MAX_VISION_LABELS
) -> list[dict]:
    """Flatten the persistent ranges into one label per validated active layer.

    Uses observed layers when available so sparse layer numbering cannot explode
    into millions of empty layers, and enforces an explicit ``max_labels`` cap.
    """

    if max_labels < 0:
        raise ValueError("max_labels must be non-negative")

    anchors: dict[str, Finding] = {}
    for finding in result.findings:
        if finding.code in CAMERA_VISIBLE_CODES and finding.code not in anchors:
            anchors[finding.code] = finding

    observed = sorted({int(l) for l in getattr(result, "observed_layers", ()) if int(l) >= 0})

    labels: list[dict] = []
    for code, ranges in sorted(result.active_at_layer.items()):
        if code not in CAMERA_VISIBLE_CODES:
            continue
        anchor = anchors.get(code)
        for start, end in ranges:
            s_int = int(start)
            e_int = int(end)
            if e_int < s_int:
                continue
            if observed:
                lo = bisect.bisect_left(observed, s_int)
                hi = bisect.bisect_right(observed, e_int)
                layer_seq = observed[lo:hi]
            else:
                span = e_int - s_int + 1
                if len(labels) + span > max_labels:
                    raise ValueError(
                        f"vision label export exceeds maximum label budget ({max_labels})"
                    )
                layer_seq = range(s_int, e_int + 1)
            if len(labels) + len(layer_seq) > max_labels:
                raise ValueError(
                    f"vision label export exceeds maximum label budget ({max_labels})"
                )
            for layer in layer_seq:
                labels.append(
                    emit_vision_label(
                        code,
                        layer,
                        origin_layer=s_int,
                        severity=anchor.severity if anchor is not None else "",
                        x_mm=anchor.x_mm if anchor is not None else None,
                        y_mm=anchor.y_mm if anchor is not None else None,
                        z_mm=(
                            anchor.z_mm
                            if anchor is not None and layer == s_int
                            else None
                        ),
                    )
                )
    labels.sort(key=lambda row: (row["layer"], row["code"]))
    return labels


def vision_label_manifest(result: SimulationResult) -> dict:
    """Return the opt-in label manifest: allow-list, refusals, ranges, labels."""

    labels = vision_labels(result)
    per_layer: dict[int, list[str]] = {}
    for label in labels:
        per_layer.setdefault(label["layer"], []).append(label["code"])

    return {
        "schema": "printguard.vision_labels/v1",
        "allowed_codes": sorted(CAMERA_VISIBLE_CODES),
        "refused_codes": [
            {"code": code, "reason": _VISION_REFUSAL_REASON.get(code, _UNDECLARED_REFUSAL_REASON)}
            for code in sorted(VISION_REFUSED_CODES)
        ],
        "active_at_layer": {
            code: [list(pair) for pair in ranges]
            for code, ranges in sorted(result.active_at_layer.items())
        },
        "labels": labels,
        "labels_by_layer": {layer: codes for layer, codes in sorted(per_layer.items())},
        "label_count": len(labels),
        "finding_count": len(result.findings),
    }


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
