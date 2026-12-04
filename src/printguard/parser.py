"""Fast G-code and 3MF parser.

No mandatory dependencies: pure Python 3.10+ standard library.  The parser is
written as a single flat pass with ``str.split`` tokenisation because a regular
expression per move costs more than the whole simulation on a 100k-move file.

Supported gcode surface
-----------------------
* ``G0`` / ``G1`` linear moves, ``G2`` / ``G3`` arcs (linearised)
* ``G90`` / ``G91`` positioning, ``M82`` / ``M83`` extrusion mode, ``G92``
* ``M204`` acceleration, ``M205`` jerk, ``M104`` / ``M109`` / ``M140`` / ``M190``
* ``T0``..``T15`` tool changes and Bambu ``M620 S<n>A`` / ``M620.10 ... L<mm>``
* ``; TYPE:`` / ``; FEATURE:`` feature tags
* ``; CHANGE_LAYER`` / ``; LAYER_CHANGE`` / ``;LAYER:`` markers, with a Z-rise
  fallback for gcode that carries no layer markers

Model body versus prime wipes
-----------------------------
Moves before the first layer marker are tagged ``feature_type="Start"`` and
moves after ``; EXECUTABLE_BLOCK_END`` are tagged ``feature_type="End"``.  All
other moves keep their sliced feature name, so the simulator can ignore the
Bambu start/end prime and wipe sequences without a second parse.
"""

from __future__ import annotations

import codecs
import gzip
import hashlib
import io
import json
import math
import os
import zipfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Move",
    "FlushEvent",
    "ParsedGcode",
    "load_gcode_or_3mf",
    "parse_gcode",
    "parse_gcode_lines",
    "FILAMENT_AREA_MM2",
    "MAX_UNCOMPRESSED_BYTES",
]

#: Cross-sectional area of 1.75 mm filament, mm^2.
FILAMENT_AREA_MM2 = math.pi * (1.75 / 2.0) ** 2

#: Default cap on how many bytes a single input may expand to.
MAX_UNCOMPRESSED_BYTES = 120_000_000

_ARC_MAX_SEG_MM = 0.5
_ARC_MAX_SEGMENTS = 64
_CHUNK = 1 << 20
_STREAM_CHUNK = 65536

_META_KEYS = frozenset(
    {
        "filament_type",
        "filament_settings_id",
        "nozzle_temperature",
        "nozzle_temperature_initial_layer",
        "bed_temperature",
        "bed_temperature_initial_layer",
        "printer_model",
        "printer_settings_id",
        "generated_by",
        "print_settings_id",
        "max_layer_z",
        "total_layer_number",
        "flush_volumes_matrix",
        "layer_height",
        "nozzle_diameter",
        "filament_diameter",
        "slicer",
    }
)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Move:
    """One straight segment in machine space.

    ``extrude_mm`` is positive filament consumption and ``is_travel`` is true
    when the move deposits no material.  ``feature_type`` is the sliced feature
    name, or ``"Start"`` / ``"End"`` for prime, wipe and park sequences.
    """

    line_no: int
    layer: int
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    extrude_mm: float
    feed_mm_min: float
    tool: int
    is_travel: bool
    is_retract: bool
    feature_type: str

    @property
    def length_mm(self) -> float:
        dx = self.x1 - self.x0
        dy = self.y1 - self.y0
        dz = self.z1 - self.z0
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @property
    def speed_mm_s(self) -> float:
        return self.feed_mm_min / 60.0


@dataclass(slots=True)
class FlushEvent:
    """A purge between two tools.

    ``flush_mm`` is filament length and ``flush_mm3`` is volume.  Both are
    ``-1.0`` when the gcode did not report the purge length, so callers can
    tell "zero purge" from "unknown purge".
    """

    line_no: int
    layer: int
    from_tool: int
    to_tool: int
    flush_mm: float
    flush_mm3: float
    from_material: str
    to_material: str


@dataclass
class ParsedGcode:
    """Everything the simulator needs from one slice."""

    source_name: str = "<text>"
    source_sha256: str = ""
    moves: list[Move] = field(default_factory=list)
    flush_events: list[FlushEvent] = field(default_factory=list)
    layer_count: int = 0
    max_z_mm: float = 0.0
    materials: list[str] = field(default_factory=list)
    bed_temp_c: float | None = None
    nozzle_temp_c: float | None = None
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------


def _check_zip_member(name: str) -> None:
    normalised = name.replace("\\", "/")
    if normalised.startswith("/"):
        raise ValueError(f"unsafe archive member (absolute path): {name!r}")
    if len(normalised) > 1 and normalised[1] == ":":
        raise ValueError(f"unsafe archive member (drive letter): {name!r}")
    parts = normalised.split("/")
    if ".." in parts:
        raise ValueError(f"unsafe archive member (parent traversal): {name!r}")


def _iter_bounded_stream_lines(
    fh, max_bytes: int, limit_message_prefix: str
) -> Iterable[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    total = 0
    carry = ""
    while True:
        block = fh.read(_STREAM_CHUNK)
        if not block:
            break
        total += len(block)
        if total > max_bytes:
            raise ValueError(f"{limit_message_prefix} ({total} > {max_bytes})")
        chunk_text = decoder.decode(block, final=False)
        if not chunk_text:
            continue
        buf = carry + chunk_text
        parts = buf.split("\n")
        carry = parts.pop()
        for line in parts:
            yield line[:-1] if line.endswith("\r") else line
    tail = carry + decoder.decode(b"", final=True)
    if tail:
        yield tail[:-1] if tail.endswith("\r") else tail


def _sha256_file(path: str) -> str:
    """Digest of the input bytes themselves, never of a parse result."""

    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


_MAX_META_MEMBER_BYTES = 2_000_000
_PROJECT_SETTINGS_KEYS = (
    "print_settings_id",
    "from",
    "enable_prime_tower",
    "prime_tower_width",
    "wipe_tower_x",
    "wipe_tower_y",
    "different_settings_to_system",
    "filament_colour",
    "filament_type",
    "filament_settings_id",
)


def _read_zip_member_text(
    zf: zipfile.ZipFile, member_info: zipfile.ZipInfo, max_bytes: int = _MAX_META_MEMBER_BYTES
) -> str | None:
    """Safely read a bounded UTF-8 metadata member from an open 3MF archive."""
    _check_zip_member(member_info.filename)
    if member_info.file_size > max_bytes:
        return None
    chunks: list[bytes] = []
    total = 0
    with zf.open(member_info) as fh:
        while True:
            block = fh.read(_STREAM_CHUNK)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                return None
            chunks.append(block)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _extract_archive_metadata(zf: zipfile.ZipFile) -> dict[str, object]:
    """Extract compact slicer project/model metadata from a Bambu/Orca 3MF archive."""
    by_lower = {info.filename.lower(): info for info in zf.infolist()}
    archive_meta: dict[str, object] = {}

    proj_info = by_lower.get("metadata/project_settings.config")
    if proj_info is not None:
        raw_proj = _read_zip_member_text(zf, proj_info)
        if raw_proj:
            try:
                proj = json.loads(raw_proj)
                if isinstance(proj, dict):
                    for key in _PROJECT_SETTINGS_KEYS:
                        if key in proj:
                            archive_meta[key] = proj[key]
            except (ValueError, TypeError):
                pass

    return archive_meta


def _parse_zip_gcode(
    path_or_bio, max_bytes: int, source_name: str, source_sha256: str = ""
) -> ParsedGcode:
    try:
        zf = zipfile.ZipFile(path_or_bio)
    except zipfile.BadZipFile as exc:  # pragma: no cover - defensive
        raise ValueError(f"not a readable 3MF/ZIP archive: {exc}") from exc

    with zf:
        declared = 0
        plates: list[tuple[int, str]] = []
        fallback: list[tuple[int, str]] = []
        for info in zf.infolist():
            _check_zip_member(info.filename)
            declared += max(0, info.file_size)
            if declared > max_bytes:
                raise ValueError(
                    "archive expands beyond the uncompressed byte limit "
                    f"({declared} > {max_bytes})"
                )
            base = info.filename.rsplit("/", 1)[-1]
            if base.lower().endswith(".gcode"):
                fallback.append((info.file_size, info.filename))
                if base.lower().startswith("plate_") and "/metadata/" in (
                    "/" + info.filename.lower()
                ):
                    plates.append((info.file_size, info.filename))

        candidates = plates or fallback
        if not candidates:
            raise ValueError("no .gcode entry found inside the archive")
        candidates.sort(reverse=True)
        target = candidates[0][1]

        try:
            with zf.open(target) as fh:
                parsed = parse_gcode_lines(
                    _iter_bounded_stream_lines(
                        fh,
                        max_bytes,
                        "archive member expands beyond the uncompressed byte limit",
                    ),
                    source_name=source_name,
                    source_sha256=source_sha256,
                )
            archive_meta = _extract_archive_metadata(zf)
            if archive_meta:
                parsed.metadata["archive_meta"] = archive_meta
            return parsed
        except (zipfile.BadZipFile, RuntimeError, zlib.error, EOFError) as exc:
            raise ValueError(
                f"corrupt or invalid compressed 3MF member {target!r}: {exc}"
            ) from exc


def _parse_file_gcode(path: str, max_bytes: int) -> ParsedGcode:
    source_name = os.path.basename(path)
    source_sha256 = _sha256_file(path)
    lower = path.lower()
    if lower.endswith(".3mf") or lower.endswith(".zip"):
        return _parse_zip_gcode(path, max_bytes, source_name, source_sha256)
    with open(path, "rb") as _head:
        magic = _head.read(4)
    if magic[:2] == b"PK":
        return _parse_zip_gcode(path, max_bytes, source_name, source_sha256)

    if lower.endswith(".gz") or magic[:2] == b"\x1f\x8b":
        with gzip.open(path, "rb") as fh:
            return parse_gcode_lines(
                _iter_bounded_stream_lines(
                    fh, max_bytes, "gcode expands beyond the byte limit"
                ),
                source_name=source_name,
                source_sha256=source_sha256,
            )

    size = os.path.getsize(path)
    if size > max_bytes:
        raise ValueError(
            f"gcode file is larger than the byte limit ({size} > {max_bytes})"
        )
    with open(path, "rb") as fh:
        return parse_gcode_lines(
            _iter_bounded_stream_lines(
                fh, max_bytes, "gcode file exceeds the byte limit while reading"
            ),
            source_name=source_name,
            source_sha256=source_sha256,
        )


def load_gcode_or_3mf(
    path_or_text, *, max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES
) -> ParsedGcode:
    """Parse raw gcode text, a ``.gcode`` file, or a ``.3mf`` archive.

    ``.3mf`` files are ZIP archives; ``Metadata/plate_*.gcode`` is preferred and
    any other ``*.gcode`` entry is used as a fallback.

    Security
    --------
    * ZIP members with ``..``, a leading ``/`` or a drive letter are rejected.
    * The declared uncompressed total and the streamed read are both capped by
      ``max_uncompressed_bytes``.
    * ``NaN`` / ``Inf`` coordinates raise :class:`ValueError`.
    """

    if isinstance(path_or_text, (bytes, bytearray)):
        raw = bytes(path_or_text)
        if raw[:2] == b"PK":
            return _parse_zip_gcode(
                io.BytesIO(raw),
                max_uncompressed_bytes,
                "<3mf_bytes>",
                hashlib.sha256(raw).hexdigest(),
            )
        if len(raw) > max_uncompressed_bytes:
            raise ValueError(
                f"gcode bytes exceed the byte limit ({len(raw)} > {max_uncompressed_bytes})"
            )
        return parse_gcode_lines(
            _iter_bounded_stream_lines(
                io.BytesIO(raw),
                max_uncompressed_bytes,
                "gcode bytes exceed the byte limit",
            ),
            source_name="<bytes>",
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    if isinstance(path_or_text, os.PathLike):
        return _parse_file_gcode(os.fspath(path_or_text), max_uncompressed_bytes)

    text = str(path_or_text)
    looks_like_path = (
        "\n" not in text
        and "\r" not in text
        and len(text) < 4096
        and text.strip() == text
    )
    if looks_like_path and os.path.isfile(text):
        return _parse_file_gcode(text, max_uncompressed_bytes)
    return parse_gcode(text, source_name="<text>")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _merge_materials(materials: list[str], value: str) -> None:
    known = {m.upper() for m in materials}
    for part in value.replace('"', "").replace("'", "").split(";"):
        item = part.strip()
        if not item:
            continue
        if item.upper() not in known:
            materials.append(item)
            known.add(item.upper())


def _material_for(materials: list[str], index: int) -> str:
    if 0 <= index < len(materials):
        return materials[index]
    return materials[0] if materials else "PLA"


def _tok_float(parts: list[str], letter: str) -> float | None:
    """First ``<letter><number>`` parameter value in a token list.

    Tolerates command suffixes used by Bambu firmware, for example ``S1A``.
    """

    for token in parts[1:]:
        if token[:1] == letter:
            text = token[1:]
            end = 0
            length = len(text)
            while end < length and (text[end].isdigit() or text[end] in "+-."):
                end += 1
            if end == 0:
                return None
            try:
                return float(text[:end])
            except ValueError:
                return None
    return None


def _tok_int(parts: list[str], letter: str) -> int | None:
    value = _tok_float(parts, letter)
    if value is None or not math.isfinite(value):
        return None
    return int(value)


def _linearize_arc(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    i_off: float | None,
    j_off: float | None,
    radius: float | None,
    clockwise: bool,
    warnings: list[str],
    line_no: int,
) -> list[tuple[float, float]] | None:
    """Return the interior and end points of an arc, excluding the start."""

    cx: float
    cy: float
    if i_off is not None or j_off is not None:
        cx = x0 + (i_off or 0.0)
        cy = y0 + (j_off or 0.0)
    elif radius is not None:
        dx = x1 - x0
        dy = y1 - y0
        chord = math.hypot(dx, dy)
        r = abs(radius)
        if chord < 1e-9 or r < chord / 2.0 - 1e-9:
            return None
        half = math.sqrt(max(0.0, r * r - (chord / 2.0) ** 2))
        mx = (x0 + x1) / 2.0
        my = (y0 + y1) / 2.0
        ux = -dy / chord
        uy = dx / chord
        # Positive R keeps the arc minor; negative R selects the major arc.
        sign = 1.0 if clockwise else -1.0
        if radius < 0.0:
            sign = -sign
        cx = mx + sign * half * ux
        cy = my + sign * half * uy
    else:
        return None

    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    two_pi = 2.0 * math.pi
    if clockwise:
        sweep = -((a0 - a1) % two_pi)
        if abs(sweep) < 1e-9:
            sweep = -two_pi
    else:
        sweep = (a1 - a0) % two_pi
        if abs(sweep) < 1e-9:
            sweep = two_pi

    r_eff = math.hypot(x0 - cx, y0 - cy)
    arc_len = abs(sweep) * r_eff
    segments = int(arc_len / _ARC_MAX_SEG_MM) + 2
    if segments < 2:
        segments = 2
    elif segments > _ARC_MAX_SEGMENTS:
        segments = _ARC_MAX_SEGMENTS

    if r_eff <= 1e-9:
        warnings.append(f"line {line_no}: arc with zero radius was linearised")
        return [(x1, y1)]

    points: list[tuple[float, float]] = []
    for step in range(1, segments + 1):
        angle = a0 + sweep * (step / segments)
        points.append((cx + r_eff * math.cos(angle), cy + r_eff * math.sin(angle)))
    points[-1] = (x1, y1)
    return points


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def parse_gcode(text: str, source_name: str = "<text>") -> ParsedGcode:
    """Parse gcode text into a :class:`ParsedGcode`."""
    return parse_gcode_lines(
        text.splitlines(),
        source_name=source_name,
        source_sha256=hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
    )


def parse_gcode_lines(
    lines: Iterable[str],
    source_name: str = "<text>",
    source_sha256: str = "",
) -> ParsedGcode:
    """Parse gcode from a streaming line iterable into a :class:`ParsedGcode`.

    ``source_sha256`` is the digest of the input bytes and is supplied by the
    loader, which is the only layer that sees them.
    """

    moves: list[Move] = []
    flush_events: list[FlushEvent] = []
    warnings: list[str] = []
    metadata: dict = {}
    materials: list[str] = []

    has_layer_marker = False
    has_brim = False

    x = 0.0
    y = 0.0
    z = 0.0
    e = 0.0
    abs_xyz = True
    abs_e = True
    feed = 1800.0
    tool = 0
    layer = -1
    layer_z = 0.0
    in_model = True
    in_end = False
    feature = "Unknown"
    max_z = 0.0
    bed_temp: float | None = None
    nozzle_temp: float | None = None
    retractions = 0
    pending_flush = -1.0
    pending_to: int | None = None
    last_swap_idx: int | None = None
    layer_count_seen = 0
    extrusion_seen = False

    append_move = moves.append
    move_type = Move
    isfinite = math.isfinite

    def _promote_to_marker_mode() -> None:
        nonlocal has_layer_marker, layer, layer_z, layer_count_seen, max_z, in_end
        if has_layer_marker:
            return
        has_layer_marker = True
        for mv in moves:
            mv.layer = 0
            if mv.feature_type != "End":
                mv.feature_type = "Start"
        for ev in flush_events:
            ev.layer = 0
        layer = -1
        layer_z = 0.0
        layer_count_seen = 0
        max_z = 0.0
        in_end = False

    def emit_flush(to_tool: int, flush_mm: float, at_line: int) -> None:
        nonlocal tool, last_swap_idx
        if to_tool == tool:
            return
        from_material = _material_for(materials, tool)
        to_material = _material_for(materials, to_tool)
        volume = flush_mm * FILAMENT_AREA_MM2 if flush_mm >= 0.0 else -1.0
        flush_events.append(
            FlushEvent(
                at_line,
                layer if layer >= 0 else 0,
                tool,
                to_tool,
                flush_mm,
                volume,
                from_material,
                to_material,
            )
        )
        last_swap_idx = len(flush_events) - 1
        tool = to_tool

    line_no = 0
    for raw_line in lines:
        line_no += 1

        semi = raw_line.find(";")
        if semi >= 0:
            comment = raw_line[semi + 1 :].strip()
            raw_line = raw_line[:semi]
            if comment:
                if comment.startswith("FEATURE:"):
                    feature = comment[8:].strip() or "Unknown"
                    if "brim" in feature.lower():
                        has_brim = True
                elif comment.startswith("TYPE:"):
                    feature = comment[5:].strip() or "Unknown"
                    if "brim" in feature.lower():
                        has_brim = True
                elif "CHANGE_LAYER" in comment or "LAYER_CHANGE" in comment:
                    _promote_to_marker_mode()
                    layer += 1
                    if layer + 1 > layer_count_seen:
                        layer_count_seen = layer + 1
                    in_model = True
                    in_end = False
                elif comment.startswith("LAYER:"):
                    try:
                        parsed_layer = int(comment[6:].strip())
                    except ValueError:
                        parsed_layer = None
                    if parsed_layer is not None:
                        _promote_to_marker_mode()
                        layer = parsed_layer
                        if parsed_layer + 1 > layer_count_seen:
                            layer_count_seen = parsed_layer + 1
                        in_model = True
                elif comment.startswith("filament_type"):
                    if "=" in comment:
                        _merge_materials(materials, comment.split("=", 1)[1])
                elif comment.startswith("EXECUTABLE_BLOCK_END") or comment.startswith(
                    "End of Gcode"
                ):
                    in_model = False
                    in_end = True
                elif "=" in comment:
                    key, _, value = comment.partition("=")
                    key = key.strip()
                    if key in _META_KEYS:
                        metadata[key] = value.strip()

        if not raw_line:
            continue

        parts = raw_line.split()
        if not parts:
            continue
        cmd = parts[0]
        if not cmd:
            continue
        head = cmd[0]

        if head == "N" and len(cmd) > 1 and cmd[1:].isdigit():
            if len(parts) < 2:
                continue
            parts = parts[1:]
            cmd = parts[0]
            head = cmd[0]

        if head == "G":
            code = cmd[1:].lstrip("0") or "0"
            try:
                gi = int(code)
            except ValueError:
                gi = -1

            if gi == 0 or gi == 1:
                gx = gy = gz = ge = gf = None
                for token in parts[1:]:
                    low_tok = token.lower()
                    if low_tok in ("nan", "+nan", "-nan", "inf", "+inf", "-inf"):
                        raise ValueError(
                            f"non-finite numeric token {token!r} at line {line_no}"
                        )
                    key = token[0]
                    if key in ("X", "Y", "Z", "E", "F") and token[1:].strip().lower() in ("nan", "+nan", "-nan", "inf", "+inf", "-inf"):
                        raise ValueError(
                            f"non-finite {key} coordinate at line {line_no}"
                        )
                    if key == "X":
                        try:
                            gx = float(token[1:])
                        except ValueError:
                            continue
                        if not isfinite(gx):
                            raise ValueError(
                                f"non-finite X coordinate at line {line_no}"
                            )
                    elif key == "Y":
                        try:
                            gy = float(token[1:])
                        except ValueError:
                            continue
                        if not isfinite(gy):
                            raise ValueError(
                                f"non-finite Y coordinate at line {line_no}"
                            )
                    elif key == "Z":
                        try:
                            gz = float(token[1:])
                        except ValueError:
                            continue
                        if not isfinite(gz):
                            raise ValueError(
                                f"non-finite Z coordinate at line {line_no}"
                            )
                    elif key == "E":
                        try:
                            ge = float(token[1:])
                        except ValueError:
                            continue
                        if not isfinite(ge):
                            raise ValueError(
                                f"non-finite E value at line {line_no}"
                            )
                    elif key == "F":
                        try:
                            gf = float(token[1:])
                        except ValueError:
                            continue
                        if not isfinite(gf):
                            raise ValueError(
                                f"non-finite feed rate at line {line_no}"
                            )

                if gf is not None and gf > 0.0:
                    feed = gf

                tx = x if gx is None else (gx if abs_xyz else x + gx)
                ty = y if gy is None else (gy if abs_xyz else y + gy)
                tz = z if gz is None else (gz if abs_xyz else z + gz)

                if ge is None:
                    delta = 0.0
                elif abs_e:
                    delta = ge - e
                    e = ge
                else:
                    delta = ge
                    e += ge

                dx = tx - x
                dy = ty - y
                dz = tz - z
                if dx == 0.0 and dy == 0.0 and dz == 0.0 and delta == 0.0:
                    continue

                if not has_layer_marker and delta > 0.0:
                    if layer < 0 or abs(tz - layer_z) > 0.02:
                        if layer < 0 or tz > layer_z:
                            layer += 1
                            layer_z = tz
                            in_model = True
                            if layer + 1 > layer_count_seen:
                                layer_count_seen = layer + 1

                if delta < 0.0:
                    retractions += 1

                eff = feature if in_model else ("End" if in_end else "Start")
                append_move(
                    move_type(
                        line_no,
                        layer if layer >= 0 else 0,
                        x,
                        y,
                        z,
                        tx,
                        ty,
                        tz,
                        delta if delta > 0.0 else 0.0,
                        feed,
                        tool,
                        delta <= 0.0,
                        delta < 0.0,
                        eff,
                    )
                )

                if delta > 0.0:
                    extrusion_seen = True
                    last_swap_idx = None
                    if in_model and tz > max_z:
                        max_z = tz

                x, y, z = tx, ty, tz

            elif gi == 2 or gi == 3:
                gx = gy = gz = ge = gf = None
                i_off = j_off = rad = None
                for token in parts[1:]:
                    low_tok = token.lower()
                    if low_tok in ("nan", "+nan", "-nan", "inf", "+inf", "-inf"):
                        raise ValueError(
                            f"non-finite numeric token {token!r} at line {line_no}"
                        )
                    key = token[0]
                    try:
                        value = float(token[1:])
                    except ValueError:
                        continue
                    if key in ("X", "Y", "Z", "E", "F", "I", "J", "R") and not isfinite(
                        value
                    ):
                        raise ValueError(
                            f"non-finite {key} value at line {line_no}"
                        )
                    if key == "X":
                        gx = value
                    elif key == "Y":
                        gy = value
                    elif key == "Z":
                        gz = value
                    elif key == "E":
                        ge = value
                    elif key == "F":
                        gf = value
                    elif key == "I":
                        i_off = value
                    elif key == "J":
                        j_off = value
                    elif key == "R":
                        rad = value

                if gf is not None and gf > 0.0:
                    feed = gf

                tx = x if gx is None else (gx if abs_xyz else x + gx)
                ty = y if gy is None else (gy if abs_xyz else y + gy)
                tz = z if gz is None else (gz if abs_xyz else z + gz)

                if ge is None:
                    total_e = 0.0
                elif abs_e:
                    total_e = ge - e
                    e = ge
                else:
                    total_e = ge
                    e += ge

                points = _linearize_arc(
                    x, y, tx, ty, i_off, j_off, rad, gi == 2, warnings, line_no
                )
                if points is None:
                    warnings.append(
                        f"line {line_no}: arc without usable I/J/R, drawn straight"
                    )
                    points = [(tx, ty)]

                if total_e < 0.0:
                    retractions += 1

                count = len(points)
                per_e = total_e / count
                px, py, pz = x, y, z
                eff = feature if in_model else ("End" if in_end else "Start")
                for index, (qx, qy) in enumerate(points):
                    frac = (index + 1) / count
                    qz = z + (tz - z) * frac
                    append_move(
                        move_type(
                            line_no,
                            layer if layer >= 0 else 0,
                            px,
                            py,
                            pz,
                            qx,
                            qy,
                            qz,
                            per_e if per_e > 0.0 else 0.0,
                            feed,
                            tool,
                            per_e <= 0.0,
                            per_e < 0.0,
                            eff,
                        )
                    )
                    px, py, pz = qx, qy, qz

                if total_e > 0.0:
                    extrusion_seen = True
                    if in_model and tz > max_z:
                        max_z = tz

                x, y, z = tx, ty, tz

            elif gi == 90:
                abs_xyz = True
            elif gi == 91:
                abs_xyz = False
            elif gi == 92:
                if len(parts) == 1:
                    x = y = z = 0.0
                    e = 0.0
                else:
                    for token in parts[1:]:
                        key = token[0]
                        try:
                            value = float(token[1:])
                        except ValueError:
                            continue
                        if key == "X":
                            x = value
                        elif key == "Y":
                            y = value
                        elif key == "Z":
                            z = value
                        elif key == "E":
                            e = value
            elif gi == 28:
                x = y = z = 0.0
            elif gi == 20:
                warnings.append(
                    f"line {line_no}: G20 inch units are not supported, ignored"
                )

        elif head == "M":
            mcode = cmd[1:]
            if mcode == "82":
                abs_e = True
            elif mcode == "83":
                abs_e = False
            elif mcode in ("104", "109"):
                value = _tok_float(parts, "S")
                if value is not None and value > 0.0:
                    nozzle_temp = value
            elif mcode in ("140", "190"):
                value = _tok_float(parts, "S")
                if value is not None and value > 0.0:
                    bed_temp = value
            elif mcode == "204":
                for token in parts[1:]:
                    if token[:1] in ("S", "P", "T"):
                        try:
                            metadata["accel_mm_s2"] = float(token[1:])
                        except ValueError:
                            pass
            elif mcode == "205":
                for token in parts[1:]:
                    if token[:1] in ("X", "Y", "S"):
                        try:
                            metadata["jerk_mm_s"] = float(token[1:])
                        except ValueError:
                            pass
            elif mcode == "566":
                for token in parts[1:]:
                    if token[:1] in ("X", "Y"):
                        try:
                            metadata["jerk_mm_s"] = float(token[1:])
                        except ValueError:
                            pass
            elif mcode == "620":
                length = _tok_float(parts, "L")
                if length is not None and length >= 0.0:
                    pending_flush = length
                slot = _tok_int(parts, "S")
                if slot is not None and 0 <= slot <= 15 and slot < 255:
                    if slot != tool:
                        pending_to = slot
                if (
                    pending_to is not None
                    and pending_to != tool
                    and pending_flush >= 0.0
                ):
                    emit_flush(pending_to, pending_flush, line_no)
                    pending_to = None
                    pending_flush = -1.0
            elif mcode.startswith("620."):
                length = _tok_float(parts, "L")
                if length is not None and length >= 0.0:
                    if pending_to is not None and pending_to != tool:
                        emit_flush(pending_to, length, line_no)
                        pending_to = None
                        pending_flush = -1.0
                    elif last_swap_idx is not None:
                        ev = flush_events[last_swap_idx]
                        new_len = max(ev.flush_mm, length) if ev.flush_mm >= 0.0 else length
                        flush_events[last_swap_idx] = FlushEvent(
                            ev.line_no,
                            ev.layer,
                            ev.from_tool,
                            ev.to_tool,
                            new_len,
                            new_len * FILAMENT_AREA_MM2,
                            ev.from_material,
                            ev.to_material,
                        )
                    else:
                        pending_flush = length

        elif head == "T":
            suffix = cmd[1:]
            if suffix.isdigit():
                new_tool = int(suffix)
                if 0 <= new_tool <= 15:
                    if new_tool != tool:
                        emit_flush(new_tool, pending_flush, line_no)
                        pending_flush = -1.0
                    else:
                        pending_flush = -1.0
                pending_to = None

    # ---- finalise -------------------------------------------------------

    layer_count = layer_count_seen
    if extrusion_seen and layer_count == 0:
        layer_count = 1

    metadata["retractions"] = retractions
    metadata["has_layer_markers"] = has_layer_marker
    metadata["has_brim"] = has_brim
    metadata["moves"] = len(moves)

    if not moves:
        warnings.append("no moves were parsed from the input")
    if not materials:
        materials = ["PLA"]
        metadata["materials_inferred"] = True

    if layer_count < 1 and moves:
        layer_count = max((m.layer for m in moves), default=0) + 1

    if not flush_events:
        metadata["flush_volume_reported"] = False
    else:
        metadata["flush_volume_reported"] = any(
            event.flush_mm >= 0.0 for event in flush_events
        )

    return ParsedGcode(
        source_name=source_name,
        source_sha256=source_sha256,
        moves=moves,
        flush_events=flush_events,
        layer_count=layer_count,
        max_z_mm=max_z,
        materials=materials,
        bed_temp_c=bed_temp,
        nozzle_temp_c=nozzle_temp,
        metadata=metadata,
        warnings=warnings,
    )
