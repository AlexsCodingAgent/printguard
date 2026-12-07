"""Pure-stdlib STL inspection and bed packing for PrintGuard.

The packer reads binary and ASCII STL files, measures exact (X, Y, Z) spans,
detects hollow frames with a centered square cavity, nests smaller parts inside
compatible frames, shelf-packs the remainder, and produces a deterministic
4-zone print order.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
import os
import re
import stat
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

_DEFAULT_BOUNDS = (248.0, 248.0, 250.0)
_CORNER_CLEARANCE_MM = 35.0
_HOLLOW_MIN_MM = 60.0
_BED_SLICE_MM = 3.0
_FLAT_MAX_MM = 6.0
_FLAT_MIN_X_MM = 40.0

MAX_STL_BYTES = 128 * 1024 * 1024
MAX_STL_TRIANGLES = 2_000_000
_STL_BINARY_BATCH_TRIANGLES = 4096

_VERTEX_RE = re.compile(
    rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE
)
_BINARY_RECORD = struct.Struct("<12fH")


@dataclass
class StlPart:
    name: str
    path: str
    x_mm: float
    y_mm: float
    z_mm: float
    inner_hole_bed_x_mm: float
    inner_hole_bed_y_mm: float
    inner_hole_all_x_mm: float
    inner_hole_all_y_mm: float
    is_hollow_frame: bool
    is_flat_slab: bool


@dataclass
class PackPlan:
    ok: bool
    plates: list[dict]
    strategy: str
    z_stack_options: list[dict]
    notes: list[str]

    def to_dict(self) -> dict:
        """Return a JSON-serialisable representation of the plan."""
        return asdict(self)


# ---------------------------------------------------------------------------
# STL reading
# ---------------------------------------------------------------------------


def _parse_vertex(raw_x: bytes, raw_y: bytes, raw_z: bytes) -> tuple[float, float, float]:
    vx, vy, vz = float(raw_x), float(raw_y), float(raw_z)
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        raise ValueError("STL contains non-finite vertex coordinate")
    return (vx, vy, vz)


def _ascii_reader(data: bytes, *, max_triangles: int = MAX_STL_TRIANGLES):
    def iterate():
        tri: list[tuple[float, float, float]] = []
        emitted = 0
        for match in _VERTEX_RE.finditer(data):
            tri.append(_parse_vertex(match.group(1), match.group(2), match.group(3)))
            if len(tri) == 3:
                emitted += 1
                if emitted > max_triangles:
                    raise ValueError(
                        f"STL triangle count exceeds limit ({max_triangles})"
                    )
                yield tri[0], tri[1], tri[2]
                tri.clear()

    return iterate


def _binary_reader(data: bytes, count: int, *, max_triangles: int = MAX_STL_TRIANGLES):
    if count > max_triangles:
        raise ValueError(f"STL triangle count exceeds limit ({count} > {max_triangles})")

    def iterate():
        view = memoryview(data)[84 : 84 + 50 * count]
        for record in _BINARY_RECORD.iter_unpack(view):
            coords = record[3:12]
            if not all(math.isfinite(v) for v in coords):
                raise ValueError("STL contains non-finite vertex coordinate")
            yield (
                (coords[0], coords[1], coords[2]),
                (coords[3], coords[4], coords[5]),
                (coords[6], coords[7], coords[8]),
            )

    return iterate


def _stl_reader(data: bytes, *, max_triangles: int = MAX_STL_TRIANGLES):
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if count > 0 and 84 + 50 * count == len(data):
            return _binary_reader(data, count, max_triangles=max_triangles)

    head = data[:4096].lstrip().lower()
    if head.startswith(b"solid") and b"facet" in data[:4096].lower():
        return _ascii_reader(data, max_triangles=max_triangles)

    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if count > 0 and 84 + 50 * count <= len(data):
            return _binary_reader(data, count, max_triangles=max_triangles)

    if data.find(b"vertex") >= 0:
        return _ascii_reader(data, max_triangles=max_triangles)

    raise ValueError("not a binary or ASCII STL file")


def _stream_binary_stl(stream, count: int, *, max_triangles: int):
    if count > max_triangles:
        raise ValueError(f"STL triangle count exceeds limit ({count} > {max_triangles})")

    def iterate():
        stream.seek(84)
        remaining = count
        batch_bytes = _STL_BINARY_BATCH_TRIANGLES * 50
        while remaining > 0:
            to_read = min(remaining * 50, batch_bytes)
            chunk = stream.read(to_read)
            if len(chunk) < to_read:
                raise ValueError("truncated binary STL file")
            for record in _BINARY_RECORD.iter_unpack(chunk):
                coords = record[3:12]
                if not all(math.isfinite(v) for v in coords):
                    raise ValueError("STL contains non-finite vertex coordinate")
                yield (
                    (coords[0], coords[1], coords[2]),
                    (coords[3], coords[4], coords[5]),
                    (coords[6], coords[7], coords[8]),
                )
            remaining -= to_read // 50

    return iterate


def _stream_ascii_stl(stream, *, max_bytes: int, max_triangles: int):
    def iterate():
        stream.seek(0)
        tri: list[tuple[float, float, float]] = []
        emitted = 0
        total_read = 0
        while True:
            line = stream.readline(65536)
            if not line:
                break
            total_read += len(line)
            if total_read > max_bytes:
                raise ValueError(f"STL file exceeds byte limit ({total_read} > {max_bytes})")
            for match in _VERTEX_RE.finditer(line):
                tri.append(_parse_vertex(match.group(1), match.group(2), match.group(3)))
                if len(tri) == 3:
                    emitted += 1
                    if emitted > max_triangles:
                        raise ValueError(
                            f"STL triangle count exceeds limit ({max_triangles})"
                        )
                    yield tri[0], tri[1], tri[2]
                    tri.clear()

    return iterate


def _stl_stream_reader(stream, file_size: int, *, max_bytes: int, max_triangles: int):
    stream.seek(0)
    head_raw = stream.read(4096)
    if file_size >= 84 and len(head_raw) >= 84:
        count = struct.unpack_from("<I", head_raw, 80)[0]
        if count > 0 and 84 + 50 * count == file_size:
            return _stream_binary_stl(stream, count, max_triangles=max_triangles)

    head = head_raw.lstrip().lower()
    if head.startswith(b"solid") and b"facet" in head_raw.lower():
        return _stream_ascii_stl(stream, max_bytes=max_bytes, max_triangles=max_triangles)

    if file_size >= 84 and len(head_raw) >= 84:
        count = struct.unpack_from("<I", head_raw, 80)[0]
        if count > 0 and 84 + 50 * count <= file_size:
            return _stream_binary_stl(stream, count, max_triangles=max_triangles)

    stream.seek(0)
    probe = stream.read(min(file_size, 65536))
    if b"vertex" in probe.lower():
        return _stream_ascii_stl(stream, max_bytes=max_bytes, max_triangles=max_triangles)

    raise ValueError("not a binary or ASCII STL file")


def _round(value: float) -> float:
    return round(value, 4)


def _collect_bounds(reader) -> tuple[tuple[float, ...], int]:
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    count = 0
    for triangle in reader():
        count += 1
        for vx, vy, vz in triangle:
            if vx < min_x:
                min_x = vx
            if vx > max_x:
                max_x = vx
            if vy < min_y:
                min_y = vy
            if vy > max_y:
                max_y = vy
            if vz < min_z:
                min_z = vz
            if vz > max_z:
                max_z = vz
    if count == 0:
        raise ValueError("STL contains no triangles")
    return (min_x, min_y, min_z, max_x, max_y, max_z), count


def _covers_center(triangle, cx: float, cy: float) -> bool:
    (x1, y1, _), (x2, y2, _), (x3, y3, _) = triangle
    determinant = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(determinant) < 1e-12:
        return False
    a = ((y2 - y3) * (cx - x3) + (x3 - x2) * (cy - y3)) / determinant
    b = ((y3 - y1) * (cx - x3) + (x1 - x3) * (cy - y3)) / determinant
    c = 1.0 - a - b
    epsilon = -1e-9
    return a >= epsilon and b >= epsilon and c >= epsilon


def _measure_cavity(
    reader,
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
) -> tuple[float, float]:
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    bed_limit = min_z + _BED_SLICE_MM

    nearest_all = math.inf
    nearest_bed = math.inf
    covered_all = False
    covered_bed = False

    for triangle in reader():
        if not covered_all and _covers_center(triangle, cx, cy):
            covered_all = True
        if (
            not covered_bed
            and all(vertex[2] <= bed_limit + 1e-6 for vertex in triangle)
            and _covers_center(triangle, cx, cy)
        ):
            covered_bed = True

        for vx, vy, vz in triangle:
            chebyshev = max(abs(vx - cx), abs(vy - cy))
            if chebyshev < nearest_all:
                nearest_all = chebyshev
            if vz <= bed_limit + 1e-6 and chebyshev < nearest_bed:
                nearest_bed = chebyshev

    span_x = max_x - min_x
    span_y = max_y - min_y
    envelope = min(span_x, span_y)

    cavity_all = 0.0 if covered_all else max(0.0, 2.0 * nearest_all)
    cavity_bed = 0.0 if covered_bed else max(0.0, 2.0 * nearest_bed)

    # A cavity that reaches the outer envelope is not a hole; it is an open
    # shell or a solid whose center is not covered by a triangle.
    if envelope <= 1e-9 or cavity_all >= envelope - 0.5:
        cavity_all = 0.0
    if envelope <= 1e-9 or cavity_bed >= envelope - 0.5:
        cavity_bed = 0.0

    return _round(min(cavity_bed, span_x, span_y)), _round(
        min(cavity_all, span_x, span_y)
    )


def inspect_stl(
    path: str | Path,
    *,
    max_bytes: int = MAX_STL_BYTES,
    max_triangles: int = MAX_STL_TRIANGLES,
) -> StlPart:
    """Measure one STL with bounded streaming reads and report spans and cavity size."""
    source = Path(path)
    with open(source, "rb") as stream:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("STL input must be a regular file")
        if st.st_size > max_bytes:
            raise ValueError(
                f"STL file exceeds byte limit ({st.st_size} > {max_bytes})"
            )
        reader = _stl_stream_reader(
            stream, st.st_size, max_bytes=max_bytes, max_triangles=max_triangles
        )
        (min_x, min_y, min_z, max_x, max_y, max_z), _count = _collect_bounds(reader)
        span_x = _round(max_x - min_x)
        span_y = _round(max_y - min_y)
        span_z = _round(max_z - min_z)
        bed_cavity, all_cavity = _measure_cavity(
            reader, min_x, min_y, min_z, max_x, max_y
        )

    # The centered square cavity must be clear at bed level and at every Z.
    is_hollow = bed_cavity >= _HOLLOW_MIN_MM and all_cavity >= _HOLLOW_MIN_MM
    is_flat = (
        span_z <= _FLAT_MAX_MM
        and span_x >= _FLAT_MIN_X_MM
        and not is_hollow
    )

    return StlPart(
        name=source.name,
        path=str(source),
        x_mm=span_x,
        y_mm=span_y,
        z_mm=span_z,
        inner_hole_bed_x_mm=bed_cavity,
        inner_hole_bed_y_mm=bed_cavity,
        inner_hole_all_x_mm=all_cavity,
        inner_hole_all_y_mm=all_cavity,
        is_hollow_frame=is_hollow,
        is_flat_slab=is_flat,
    )


# ---------------------------------------------------------------------------
# Profile adapter (the shared contract is duck-typed)
# ---------------------------------------------------------------------------


def _profile_value(profile, names: tuple[str, ...], default=None):
    if profile is None:
        return default
    if isinstance(profile, dict):
        for name in names:
            if name in profile and profile[name] is not None:
                return profile[name]
        return default
    for name in names:
        if hasattr(profile, name):
            value = getattr(profile, name)
            if value is not None:
                return value
    return default


def _usable_bounds(profile_id: str) -> tuple[float, float, float]:
    profile = None
    try:
        from .profiles import get_profile

        profile = get_profile(profile_id)
    except (ImportError, AttributeError, TypeError, ValueError):
        profile = None

    usable_x = _profile_value(
        profile,
        (
            "usable_x_mm",
            "usable_x",
            "bed_x_mm",
            "bed_x",
            "max_x_mm",
            "max_x",
        ),
    )
    usable_y = _profile_value(
        profile,
        (
            "usable_y_mm",
            "usable_y",
            "bed_y_mm",
            "bed_y",
            "max_y_mm",
            "max_y",
        ),
    )
    usable_z = _profile_value(
        profile,
        (
            "usable_z_mm",
            "usable_z",
            "bed_z_mm",
            "bed_z",
            "max_z_mm",
            "max_z",
            "height_mm",
        ),
    )

    if usable_x is None or usable_y is None:
        bed = _profile_value(
            profile,
            (
                "bed_size_mm",
                "bed_mm",
                "build_volume_mm",
                "usable_mm",
                "bed",
            ),
        )
        if isinstance(bed, (list, tuple)) and len(bed) >= 2:
            usable_x = bed[0] if usable_x is None else usable_x
            usable_y = bed[1] if usable_y is None else usable_y
            if usable_z is None and len(bed) >= 3:
                usable_z = bed[2]

    try:
        bounds = (
            float(usable_x) if usable_x is not None else _DEFAULT_BOUNDS[0],
            float(usable_y) if usable_y is not None else _DEFAULT_BOUNDS[1],
            float(usable_z) if usable_z is not None else _DEFAULT_BOUNDS[2],
        )
    except (TypeError, ValueError):
        bounds = _DEFAULT_BOUNDS

    if bounds[0] <= 0 or bounds[1] <= 0 or bounds[2] <= 0:
        return _DEFAULT_BOUNDS
    return bounds


# ---------------------------------------------------------------------------
# Shelf packing
# ---------------------------------------------------------------------------


@dataclass
class _Group:
    part: StlPart
    nested: list[dict]
    indices: list[int]
    width: float
    depth: float
    height: float


def _shelf_pack(
    items: list[tuple[int, float, float]],
    width: float,
    height: float,
    gap: float,
    origin: float = 0.0,
) -> list[tuple[int, float, float]] | None:
    if not items:
        return []
    ordered = sorted(items, key=lambda item: (-item[2], -item[1], str(item[0])))
    placements: list[tuple[int, float, float]] = []
    x = origin
    y = 0.0
    shelf_depth = 0.0

    for key, item_width, item_depth in ordered:
        if item_width > width + 1e-9 or item_depth > height + 1e-9:
            return None
        if x + item_width > width + 1e-9:
            y += shelf_depth + gap
            x = 0.0
            shelf_depth = 0.0
        if y + item_depth > height + 1e-9:
            return None
        placements.append((key, x, y))
        x += item_width + gap
        shelf_depth = max(shelf_depth, item_depth)

    return placements


def _try_plate(
    groups: list[_Group],
    width: float,
    height: float,
    gap: float,
    reserve_corner: bool,
) -> tuple[list[tuple[_Group, float, float]], bool] | None:
    items = [(index, group.width, group.depth) for index, group in enumerate(groups)]

    if reserve_corner:
        positions = _shelf_pack(
            items, width, height, gap, origin=_CORNER_CLEARANCE_MM
        )
        if positions is not None and all(
            not (x < _CORNER_CLEARANCE_MM and y < _CORNER_CLEARANCE_MM)
            for _, x, y in positions
        ):
            return [(groups[i], x, y) for i, x, y in positions], True

    positions = _shelf_pack(items, width, height, gap)
    if positions is None:
        return None
    return [(groups[i], x, y) for i, x, y in positions], False


def _zone(center_x: float, center_y: float, width: float, height: float) -> int:
    back = 1 if center_y >= height / 2.0 else 0
    right = 1 if center_x >= width / 2.0 else 0
    return 1 + back * 2 + right


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pack_parts(
    stl_paths: list[str | Path],
    *,
    profile: str = "bambu_p2s",
    gap_mm: float = 8.0,
) -> PackPlan:
    """Pack STL parts around hollow frames and across the usable bed."""
    usable_x, usable_y, usable_z = _usable_bounds(profile)
    gap = max(0.0, float(gap_mm))
    paths = list(stl_paths)

    notes: list[str] = []
    if not paths:
        return PackPlan(
            ok=False,
            plates=[],
            strategy="shelf_2d_4zone",
            z_stack_options=[],
            notes=["no parts provided"],
        )

    parts: list[StlPart | None] = []
    for path in paths:
        try:
            parts.append(inspect_stl(path))
        except (OSError, ValueError) as error:
            notes.append(f"could not inspect {Path(path).name}: {error}")
            parts.append(None)

    eligible: list[int] = []
    for index, part in enumerate(parts):
        if part is None:
            continue
        if (
            part.x_mm <= usable_x + 1e-6
            and part.y_mm <= usable_y + 1e-6
            and part.z_mm <= usable_z + 1e-6
        ):
            eligible.append(index)
        else:
            notes.append(
                f"part {part.name!r} exceeds usable volume "
                f"{_round(usable_x)}x{_round(usable_y)}x{_round(usable_z)} mm"
            )

    if not eligible:
        return PackPlan(
            ok=False,
            plates=[],
            strategy="shelf_2d_4zone",
            z_stack_options=[],
            notes=notes or ["no placeable parts"],
        )

    parts_by_index = {index: parts[index] for index in eligible}
    frame_indices = [
        index
        for index in eligible
        if parts_by_index[index] is not None
        and parts_by_index[index].is_hollow_frame
    ]
    frame_indices.sort(
        key=lambda index: -min(
            parts_by_index[index].inner_hole_all_x_mm,
            parts_by_index[index].inner_hole_all_y_mm,
        )
    )
    frame_set = set(frame_indices)
    candidate_indices = [
        index for index in eligible if index not in frame_set
    ]
    candidate_indices.sort(
        key=lambda index: -(
            parts_by_index[index].x_mm * parts_by_index[index].y_mm
        )
    )

    consumed: set[int] = set()
    groups: list[_Group] = []
    nested_any = False

    for frame_index in frame_indices:
        if frame_index in consumed:
            continue
        frame = parts_by_index[frame_index]
        if frame is None:
            continue

        hole_x = frame.inner_hole_all_x_mm
        hole_y = frame.inner_hole_all_y_mm
        if frame.inner_hole_bed_x_mm > 0:
            hole_x = min(hole_x, frame.inner_hole_bed_x_mm)
        if frame.inner_hole_bed_y_mm > 0:
            hole_y = min(hole_y, frame.inner_hole_bed_y_mm)

        available_x = hole_x - 2.0 * gap
        available_y = hole_y - 2.0 * gap
        if available_x <= 0 or available_y <= 0:
            continue

        chosen: list[int] = []
        for index in candidate_indices:
            if index in consumed:
                continue
            candidate = parts_by_index[index]
            if candidate is None:
                continue
            if candidate.x_mm + 2.0 * gap > hole_x + 1e-6:
                continue
            if candidate.y_mm + 2.0 * gap > hole_y + 1e-6:
                continue
            trial = chosen + [index]
            items = [
                (key, parts_by_index[key].x_mm, parts_by_index[key].y_mm)
                for key in trial
            ]
            if _shelf_pack(items, available_x, available_y, gap) is None:
                continue
            chosen = trial

        if not chosen:
            continue

        positions = _shelf_pack(
            [
                (key, parts_by_index[key].x_mm, parts_by_index[key].y_mm)
                for key in chosen
            ],
            available_x,
            available_y,
            gap,
        )
        if positions is None:
            continue

        offset_x = (frame.x_mm - hole_x) / 2.0
        offset_y = (frame.y_mm - hole_y) / 2.0
        nested: list[dict] = []
        heights = [frame.z_mm]
        for key, local_x, local_y in positions:
            child = parts_by_index[key]
            if child is None:
                continue
            nested.append(
                {
                    "name": child.name,
                    "path": child.path,
                    "local_x_mm": _round(offset_x + gap + local_x),
                    "local_y_mm": _round(offset_y + gap + local_y),
                    "footprint_x_mm": _round(child.x_mm),
                    "footprint_y_mm": _round(child.y_mm),
                    "height_mm": _round(child.z_mm),
                    "clearance_x_mm": _round(hole_x - child.x_mm),
                    "clearance_y_mm": _round(hole_y - child.y_mm),
                    "clearance_after_gap_mm": _round(
                        min(
                            hole_x - child.x_mm - 2.0 * gap,
                            hole_y - child.y_mm - 2.0 * gap,
                        )
                    ),
                }
            )
            heights.append(child.z_mm)
            consumed.add(key)

        consumed.add(frame_index)
        nested_any = True
        groups.append(
            _Group(
                part=frame,
                nested=nested,
                indices=[frame_index] + chosen,
                width=frame.x_mm,
                depth=frame.y_mm,
                height=max(heights),
            )
        )
        notes.append(
            f"nested {len(nested)} part(s) inside {frame.name!r} "
            f"(hole {_round(hole_x)}x{_round(hole_y)} mm)"
        )

    for index in eligible:
        if index in consumed:
            continue
        part = parts_by_index[index]
        if part is None:
            continue
        consumed.add(index)
        groups.append(
            _Group(
                part=part,
                nested=[],
                indices=[index],
                width=part.x_mm,
                depth=part.y_mm,
                height=part.z_mm,
            )
        )

    groups.sort(key=lambda group: (-group.depth, -group.width, group.part.name))

    remaining = list(groups)
    plates: list[dict] = []
    placed_part_indices: set[int] = set()
    plate_number = 0

    while remaining:
        plate_number += 1
        result = None
        subset_size = 0
        for size in range(len(remaining), 0, -1):
            subset = remaining[:size]
            outcome = _try_plate(
                subset,
                usable_x,
                usable_y,
                gap,
                reserve_corner=size > 1,
            )
            if outcome is not None:
                result = outcome
                subset_size = size
                break

        if result is None:
            blocker = remaining.pop(0)
            notes.append(
                f"could not place {blocker.part.name!r} on the "
                f"{_round(usable_x)}x{_round(usable_y)} mm bed"
            )
            continue

        placed, reserved = result
        subset = remaining[:subset_size]
        remaining = remaining[subset_size:]

        if subset_size > 1 and not reserved:
            notes.append(
                f"plate {plate_number}: {_round(_CORNER_CLEARANCE_MM)}x"
                f"{_round(_CORNER_CLEARANCE_MM)} mm corner clearance "
                "could not be reserved"
            )

        placements: list[dict] = []
        flat_items: list[dict] = []
        used_width = 0.0
        used_depth = 0.0
        max_height = 0.0

        for group, x, y in placed:
            zone = _zone(
                x + group.width / 2.0,
                y + group.depth / 2.0,
                usable_x,
                usable_y,
            )
            nested_records = []
            for child in group.nested:
                child_x = x + child["local_x_mm"]
                child_y = y + child["local_y_mm"]
                child_zone = _zone(
                    child_x + child["footprint_x_mm"] / 2.0,
                    child_y + child["footprint_y_mm"] / 2.0,
                    usable_x,
                    usable_y,
                )
                record = {
                    "name": child["name"],
                    "path": child["path"],
                    "x_mm": _round(child_x),
                    "y_mm": _round(child_y),
                    "z_mm": 0.0,
                    "footprint_x_mm": child["footprint_x_mm"],
                    "footprint_y_mm": child["footprint_y_mm"],
                    "height_mm": child["height_mm"],
                    "zone": child_zone,
                    "nested_in": group.part.name,
                    "clearance_x_mm": child["clearance_x_mm"],
                    "clearance_y_mm": child["clearance_y_mm"],
                    "clearance_after_gap_mm": child[
                        "clearance_after_gap_mm"
                    ],
                }
                nested_records.append(record)
                flat_items.append({**record, "kind": "nested"})

            placements.append(
                {
                    "name": group.part.name,
                    "path": group.part.path,
                    "x_mm": _round(x),
                    "y_mm": _round(y),
                    "z_mm": 0.0,
                    "footprint_x_mm": _round(group.width),
                    "footprint_y_mm": _round(group.depth),
                    "height_mm": _round(group.height),
                    "zone": zone,
                    "nested_in": None,
                    "nested": nested_records,
                }
            )
            flat_items.append(
                {
                    "name": group.part.name,
                    "x_mm": _round(x),
                    "y_mm": _round(y),
                    "z_mm": 0.0,
                    "footprint_x_mm": _round(group.width),
                    "footprint_y_mm": _round(group.depth),
                    "height_mm": _round(group.height),
                    "zone": zone,
                    "kind": "frame" if group.nested else "part",
                }
            )

            used_width = max(used_width, x + group.width)
            used_depth = max(used_depth, y + group.depth)
            max_height = max(max_height, group.height)

        for group in subset:
            placed_part_indices.update(group.indices)

        ordered = sorted(
            flat_items,
            key=lambda item: (
                _round(item["y_mm"] + item["footprint_y_mm"] / 2.0),
                item["height_mm"],
                _round(item["x_mm"] + item["footprint_x_mm"] / 2.0),
                item["name"],
            ),
        )
        print_order = [
            {
                "order": index + 1,
                "name": item["name"],
                "zone": item["zone"],
                "kind": item["kind"],
            }
            for index, item in enumerate(ordered)
        ]

        plates.append(
            {
                "plate": plate_number,
                "corner_clearance_mm": (
                    _CORNER_CLEARANCE_MM if reserved else 0.0
                ),
                "used_width_mm": _round(used_width),
                "used_depth_mm": _round(used_depth),
                "max_height_mm": _round(max_height),
                "placements": placements,
                "print_order": print_order,
            }
        )

    unplaced = [
        index for index in eligible if index not in placed_part_indices
    ]
    for index in unplaced:
        part = parts_by_index[index]
        if part is not None:
            notes.append(f"part {part.name!r} was not placed")

    flat_slabs = sorted(
        [part for part in parts if part is not None and part.is_flat_slab],
        key=lambda part: part.name,
    )
    z_stack_options: list[dict] = []
    for slab in flat_slabs:
        if slab.z_mm <= 1e-9:
            continue
        copies = int(math.floor(usable_z / slab.z_mm + 1e-9))
        if copies < 1:
            continue
        z_stack_options.append(
            {
                "kind": "single",
                "parts": [slab.name],
                "copies": copies,
                "separation_mm": 0.0,
                "release_material": "PETG",
                "stack_height_mm": _round(copies * slab.z_mm),
            }
        )
    if len(flat_slabs) > 1:
        combined_height = sum(slab.z_mm for slab in flat_slabs)
        if combined_height <= usable_z + 1e-9:
            z_stack_options.append(
                {
                    "kind": "combined",
                    "parts": [slab.name for slab in flat_slabs],
                    "copies": 1,
                    "separation_mm": 0.0,
                    "release_material": "PETG",
                    "stack_height_mm": _round(combined_height),
                }
            )

    placed_count = len(placed_part_indices)
    if plates:
        notes.append(
            f"packed {placed_count} part(s) onto {len(plates)} plate(s)"
        )

    ok = (
        not unplaced
        and len(plates) > 0
        and all(part is not None for part in parts)
    )

    return PackPlan(
        ok=ok,
        plates=plates,
        strategy=(
            "hollow_frame_nesting+shelf_2d_4zone"
            if nested_any
            else "shelf_2d_4zone"
        ),
        z_stack_options=z_stack_options,
        notes=notes,
    )
