"""Non-destructive G-code and 3MF repair helpers for PrintGuard.

The module never mutates its input.  It writes a repaired copy (``*_fixed.gcode``
or ``*_fixed.3mf``), rewrites only the plate G-code members inside a 3MF (all
other ZIP members are copied byte-for-byte), and reports the simulator verdict
before and after the repair.

Only the Python standard library is used.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import stat
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

_MAX_3MF_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_3MF_MEMBER_BYTES = 64 * 1024 * 1024
_MAX_3MF_PLATE_BYTES = 32 * 1024 * 1024
_MAX_3MF_EXPANDED_BYTES = 512 * 1024 * 1024
_MAX_3MF_MEMBERS = 4096
_3MF_COPY_CHUNK = 64 * 1024

# Cross-section of 1.75 mm filament: pi * (1.75 / 2) ** 2.
FILAMENT_AREA_MM2 = 2.405

_MIN_FEED_MM_MIN = 60.0
_DEFAULT_FEED_MM_MIN = 3000.0

_PLATE_MEMBER_RE = re.compile(r"^Metadata/plate_\d+\.gcode$", re.IGNORECASE)
_MOVE_RE = re.compile(r"^\s*(G0|G1|G00|G01)\b(.*)$", re.IGNORECASE)
_WORD_RE = re.compile(
    r"([A-Za-z])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
_F_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])F\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_TYPE_RE = re.compile(r"^\s*;\s*(?:TYPE|FEATURE)\s*:\s*(.*?)\s*$", re.IGNORECASE)
_Z_HINT_RE = re.compile(
    r"^\s*;\s*(Z_HEIGHT|Z)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
    re.IGNORECASE,
)
_LAYER_CHANGE_RE = re.compile(r"^\s*;\s*LAYER_CHANGE\b", re.IGNORECASE)
_TOOL_RE = re.compile(r"^\s*T(\d+)\s*$", re.IGNORECASE)
_FLUSH_RE = re.compile(r"^\s*M620\.10\b(.*)$", re.IGNORECASE)
_L_WORD_RE = re.compile(
    r"(?<![A-Za-z])L\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)
_FILAMENT_TYPE_RE = re.compile(
    r"^\s*;\s*filament_type\s*[=:]\s*(.*?)\s*$", re.IGNORECASE
)

_PROFILE_PARAM_NAMES = {
    "profile",
    "profile_id",
    "profile_name",
    "printer_profile",
    "printer",
    "profile_key",
}
_SOURCE_PARAM_NAMES = {
    "path",
    "file",
    "filename",
    "gcode_path",
    "source",
    "model",
    "gcode",
    "loaded",
    "document",
    "data",
    "input_path",
}
_DARK_PARAM_NAMES = {"dark_filament", "dark_mode", "is_dark", "dark"}
_PATH_LIKE_NAMES = {"path", "file", "filename", "gcode_path", "input_path"}
_MODEL_LIKE_NAMES = {"model", "gcode", "loaded", "document", "data"}


@dataclass
class FixReport:
    """Result of a non-destructive repair run."""

    ok: bool
    output_path: str
    changes: list[str]
    before_verdict: str
    after_verdict: str
    before_findings: int
    after_findings: int

    def to_dict(self) -> dict:
        """Return a JSON-serialisable representation of the report."""
        return asdict(self)


class _Line:
    __slots__ = (
        "body",
        "ending",
        "is_move",
        "code",
        "comment",
        "x",
        "y",
        "z",
        "f",
        "has_f",
        "e_delta",
        "dist_xy",
        "layer",
        "top",
        "extrude",
    )

    def __init__(self, body: str, ending: str) -> None:
        self.body = body
        self.ending = ending
        self.is_move = False
        self.code = ""
        self.comment = ""
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.f = 0.0
        self.has_f = False
        self.e_delta = 0.0
        self.dist_xy = 0.0
        self.layer = 0
        self.top = False
        self.extrude = False


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------


def _split_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n") or line.endswith("\r"):
        return line[:-1], line[-1]
    return line, ""


def _split_comment(body: str) -> tuple[str, str]:
    index = body.find(";")
    if index < 0:
        return body, ""
    return body[:index], body[index:]


def _fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _words(text: str) -> dict[str, float]:
    return {m.group(1).upper(): float(m.group(2)) for m in _WORD_RE.finditer(text)}


def _is_top_type(value: str) -> bool:
    lowered = value.strip().lower()
    return (
        lowered.startswith("top")
        or "top surface" in lowered
        or "top solid infill" in lowered
    )


# ---------------------------------------------------------------------------
# G-code analysis
# ---------------------------------------------------------------------------


def _analyze(lines: list[str]):
    has_layer_change = any(
        _LAYER_CHANGE_RE.match(_split_ending(raw)[0]) for raw in lines
    )

    infos: list[_Line] = []
    layer_time: dict[int, float] = {}
    layer_z: dict[int, float] = {}

    x = y = z = 0.0
    feed = 0.0
    e_last = 0.0
    absolute_e = True
    relative_xyz = False
    layer = 0
    seen_hint: float | None = None
    top = False

    for raw in lines:
        body, ending = _split_ending(raw)

        z_hint = _Z_HINT_RE.match(body)
        if z_hint:
            value = float(z_hint.group(2))
            if not has_layer_change:
                if seen_hint is None:
                    if infos:
                        layer += 1
                elif abs(value - seen_hint) > 1e-9:
                    layer += 1
                seen_hint = value
            layer_z[layer] = max(layer_z.get(layer, -1e9), value)
        elif _LAYER_CHANGE_RE.match(body):
            layer += 1
            seen_hint = None

        type_match = _TYPE_RE.match(body)
        if type_match:
            top = _is_top_type(type_match.group(1))

        code, comment = _split_comment(body)
        stripped = code.strip()

        if not stripped:
            info = _Line(body, ending)
            info.code = code
            info.comment = comment
            info.layer = layer
            info.top = top
            infos.append(info)
            continue

        upper = stripped.upper()
        if re.match(r"^M82\b", upper):
            absolute_e = True
        elif re.match(r"^M83\b", upper):
            absolute_e = False
        elif re.match(r"^G90\b", upper):
            relative_xyz = False
        elif re.match(r"^G91\b", upper):
            relative_xyz = True

        move = _MOVE_RE.match(stripped)
        if not move:
            info = _Line(body, ending)
            info.code = code
            info.comment = comment
            info.layer = layer
            info.top = top
            infos.append(info)
            continue

        params = _words(move.group(2))
        nx, ny, nz = x, y, z
        if "X" in params:
            nx = x + params["X"] if relative_xyz else params["X"]
        if "Y" in params:
            ny = y + params["Y"] if relative_xyz else params["Y"]
        if "Z" in params:
            nz = z + params["Z"] if relative_xyz else params["Z"]
        if (
            not has_layer_change
            and seen_hint is None
            and nz > z + 0.02
            and (infos or nz > 0.02)
        ):
            layer += 1
            layer_z[layer] = max(layer_z.get(layer, -1e9), nz)

        feed_used = params.get("F", feed)
        e_delta = 0.0
        if "E" in params:
            e_value = params["E"]
            if absolute_e:
                e_delta = e_value - e_last
                e_last = e_value
            else:
                e_delta = e_value

        command = move.group(1).upper()
        extrude = command in ("G1", "G01") and e_delta > 0.0

        dist_xy = math.hypot(nx - x, ny - y)
        dist_3d = math.sqrt(dist_xy * dist_xy + (nz - z) * (nz - z))

        if extrude and nz > layer_z.get(layer, -1e9):
            layer_z[layer] = nz
        if feed_used > 0 and dist_3d > 0 and extrude:
            layer_time[layer] = layer_time.get(layer, 0.0) + dist_3d / (
                feed_used / 60.0
            )

        info = _Line(body, ending)
        info.is_move = True
        info.code = code
        info.comment = comment
        info.x, info.y, info.z = nx, ny, nz
        info.f = float(feed_used)
        info.has_f = "F" in params
        info.e_delta = e_delta
        info.dist_xy = dist_xy
        info.layer = layer
        info.top = top
        info.extrude = extrude
        infos.append(info)

        x, y, z = nx, ny, nz
        if feed_used > 0:
            feed = feed_used

    return infos, layer_time, layer_z


# ---------------------------------------------------------------------------
# Material / flush helpers
# ---------------------------------------------------------------------------


def _parse_materials(lines: list[str]) -> list[str]:
    materials: list[str] = []
    for raw in lines:
        body, _ = _split_ending(raw)
        match = _FILAMENT_TYPE_RE.match(body)
        if not match:
            continue
        for token in re.split(r"[;,]+", match.group(1)):
            cleaned = token.strip().strip('"').strip("'").upper()
            if cleaned:
                materials.append(cleaned)
    return materials


def _is_pla(material: str) -> bool:
    return "PLA" in material.upper()


def _is_petg(material: str) -> bool:
    return "PETG" in material.upper()


def _pla_active(tool: int, materials: list[str]) -> bool:
    if materials and 0 <= tool < len(materials):
        return _is_pla(materials[tool])
    # Unknown material: the default profile is PLA, so cap conservatively.
    return True


def _is_polymer_swap(params: dict[str, float], materials: list[str]) -> bool:
    if not materials:
        # A filament-change command in a file without a material header is
        # treated as a polymer swap; the repair only adds purge volume.
        return True
    a_value = params.get("A")
    b_value = params.get("B")
    if (
        a_value is not None
        and b_value is not None
        and int(a_value) != int(b_value)
    ):
        for base in (1, 0):
            a_index = int(a_value) - base
            b_index = int(b_value) - base
            if 0 <= a_index < len(materials) and 0 <= b_index < len(materials):
                a_material = materials[a_index]
                b_material = materials[b_index]
                return (
                    _is_pla(a_material) and _is_petg(b_material)
                ) or (_is_petg(a_material) and _is_pla(b_material))
    # A and B are flags in many slicers, so fall back to the file-level
    # material set whenever the pair is absent, equal, or unmappable.
    return any(_is_pla(m) for m in materials) and any(_is_petg(m) for m in materials)


def _bump_flush(
    body: str, materials: list[str], required_length: float
) -> tuple[str, bool]:
    code, comment = _split_comment(body)
    match = _FLUSH_RE.match(code)
    if not match:
        return body, False
    params = _words(match.group(1))
    if not _is_polymer_swap(params, materials):
        return body, False
    length_match = _L_WORD_RE.search(code)
    if not length_match:
        return body, False
    current = float(length_match.group(1))
    if current + 1e-9 >= required_length:
        return body, False
    new_code = (
        code[: length_match.start(1)]
        + _fmt(required_length)
        + code[length_match.end(1) :]
    )
    return new_code + comment, True


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------


def _rewrite(
    infos: list[_Line],
    layer_time: dict[int, float],
    layer_z: dict[int, float],
    *,
    max_top_speed_mm_s: float,
    min_layer_time_s: float,
    min_polymer_flush_mm3: float,
    max_vol_flow_pla: float,
    materials: list[str],
    prefix: str,
) -> tuple[str, list[str]]:
    factors: dict[int, float] = {}
    if min_layer_time_s > 0:
        target_layer_s = min_layer_time_s * 1.05
        for layer, duration in layer_time.items():
            z_value = layer_z.get(layer, 0.0)
            if z_value > 8.0 and 0.0 < duration < target_layer_s:
                factors[layer] = duration / target_layer_s

    top_cap = max(1.0, max_top_speed_mm_s * 60.0)
    required_length = (
        math.ceil((min_polymer_flush_mm3 / FILAMENT_AREA_MM2) * 10.0) / 10.0
        if min_polymer_flush_mm3 > 0
        else 0.0
    )

    top_count = 0
    vol_count = 0
    flush_count = 0
    slowed: dict[int, int] = {}

    out: list[str] = []
    out_feed: float | None = None
    active_tool = 0

    for info in infos:
        if not info.is_move:
            tool_match = _TOOL_RE.match(info.code.strip())
            if tool_match:
                active_tool = int(tool_match.group(1))

            body = info.body
            if min_polymer_flush_mm3 > 0:
                new_body, bumped = _bump_flush(body, materials, required_length)
                if bumped:
                    flush_count += 1
                    body = new_body
            out.append(body + info.ending)
            continue

        effective = info.f if info.f > 0 else (out_feed or _DEFAULT_FEED_MM_MIN)
        new_feed = effective

        if info.top and new_feed > top_cap + 1e-9:
            new_feed = top_cap
            top_count += 1

        factor = factors.get(info.layer, 1.0)
        if factor < 1.0 and info.extrude:
            new_feed = max(new_feed * factor, _MIN_FEED_MM_MIN)
            slowed[info.layer] = slowed.get(info.layer, 0) + 1

        if (
            info.extrude
            and info.e_delta > 0
            and info.dist_xy > 1e-9
            and max_vol_flow_pla > 0
            and _pla_active(active_tool, materials)
        ):
            flow_cap = (
                max_vol_flow_pla
                * info.dist_xy
                * 60.0
                / (info.e_delta * FILAMENT_AREA_MM2)
            )
            if flow_cap < new_feed - 1e-9:
                new_feed = max(flow_cap, _MIN_FEED_MM_MIN)
                vol_count += 1

        code = info.code
        if abs(new_feed - effective) > 1e-6:
            if info.has_f:
                code = _F_TOKEN_RE.sub(
                    lambda _match: "F" + _fmt(new_feed), code, count=1
                )
            else:
                code = code.rstrip() + " F" + _fmt(new_feed)

        out.append(code + info.comment + info.ending)
        out_feed = new_feed

    changes: list[str] = []
    if top_count:
        changes.append(
            f"{prefix}top-surface feedrate capped at {_fmt(top_cap)} mm/min "
            f"({_fmt(top_cap / 60.0)} mm/s): {top_count} move(s)"
        )
    for layer in sorted(slowed):
        changes.append(
            f"{prefix}layer Z={_fmt(layer_z.get(layer, 0.0))} mm slowed to reach "
            f"{_fmt(min_layer_time_s)} s "
            f"(estimated {_fmt(layer_time.get(layer, 0.0))} s): "
            f"{slowed[layer]} move(s)"
        )
    if vol_count:
        changes.append(
            f"{prefix}volumetric flow capped at {_fmt(max_vol_flow_pla)} mm3/s "
            f"for PLA: {vol_count} move(s)"
        )
    if flush_count:
        changes.append(
            f"{prefix}M620.10 flush raised to >= {_fmt(min_polymer_flush_mm3)} mm3 "
            f"(L >= {_fmt(required_length)} mm): {flush_count} swap(s)"
        )

    return "".join(out), changes


def _fix_text(
    text: str,
    *,
    max_top_speed_mm_s: float,
    min_layer_time_s: float,
    min_polymer_flush_mm3: float,
    max_vol_flow_pla: float,
    prefix: str = "",
) -> tuple[str, list[str]]:
    lines = text.splitlines(keepends=True)
    infos, layer_time, layer_z = _analyze(lines)
    materials = _parse_materials(lines)
    return _rewrite(
        infos,
        layer_time,
        layer_z,
        max_top_speed_mm_s=max_top_speed_mm_s,
        min_layer_time_s=min_layer_time_s,
        min_polymer_flush_mm3=min_polymer_flush_mm3,
        max_vol_flow_pla=max_vol_flow_pla,
        materials=materials,
        prefix=prefix,
    )


# ---------------------------------------------------------------------------
# File output
# ---------------------------------------------------------------------------


def _write_text(destination: Path, text: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8", newline="") as stream:
        stream.write(text)


def _fix_gcode_file(source: Path, destination: Path, **params) -> list[str]:
    text = source.read_text(encoding="utf-8", errors="replace")
    repaired, changes = _fix_text(text, **params)
    _write_text(destination, repaired)
    return changes


def _bounded_3mf_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = archive.infolist()
    if len(members) > _MAX_3MF_MEMBERS:
        raise ValueError("3MF member count exceeds repair limit")
    names: set[str] = set()
    folded_names: set[str] = set()
    expanded = 0
    found_plate = False
    for info in members:
        norm = info.filename.replace("\\", "/")
        folded = norm.casefold()
        if (
            norm.startswith("/")
            or (len(norm) > 1 and norm[1] == ":")
            or ".." in norm.split("/")
            or norm in names
            or folded in folded_names
        ):
            raise ValueError(f"unsafe or duplicate 3MF member: {info.filename!r}")
        names.add(norm)
        folded_names.add(folded)
        if info.file_size < 0:
            raise ValueError(f"invalid 3MF member size: {info.filename!r}")
        plate = bool(_PLATE_MEMBER_RE.fullmatch(info.filename))
        limit = _MAX_3MF_PLATE_BYTES if plate else _MAX_3MF_MEMBER_BYTES
        expanded += info.file_size
        if info.file_size > limit or expanded > _MAX_3MF_EXPANDED_BYTES:
            raise ValueError("3MF expansion exceeds repair limit")
        found_plate |= plate
    if not found_plate:
        raise ValueError("3MF archive contains no Metadata/plate_*.gcode member")
    return members


def _fix_3mf_file(source: Path, destination: Path, **params) -> list[str]:
    changes: list[str] = []
    temporary: Path | None = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(source, flags), "rb") as raw:
            info = os.fstat(raw.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_3MF_ARCHIVE_BYTES:
                raise ValueError("3MF input must be a regular bounded archive")
            with zipfile.ZipFile(raw, "r") as archive:
                members = _bounded_3mf_members(archive)
                destination.parent.mkdir(parents=True, exist_ok=True)
                fd, name = tempfile.mkstemp(
                    prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
                )
                temporary = Path(name)
                with os.fdopen(fd, "w+b") as staging:
                    with zipfile.ZipFile(staging, "w", zipfile.ZIP_DEFLATED) as output:
                        remaining = _MAX_3MF_EXPANDED_BYTES
                        for entry in members:
                            member = zipfile.ZipInfo(entry.filename, date_time=entry.date_time)
                            member.compress_type = entry.compress_type
                            member.external_attr = entry.external_attr
                            member.internal_attr = entry.internal_attr
                            member.create_system = entry.create_system
                            member.comment = entry.comment

                            with archive.open(entry) as incoming:
                                if _PLATE_MEMBER_RE.fullmatch(entry.filename):
                                    data = incoming.read(entry.file_size + 1)
                                    if len(data) != entry.file_size:
                                        raise ValueError("3MF plate length does not match inventory")
                                    text = data.decode("utf-8", errors="replace")
                                    repaired, member_changes = _fix_text(
                                        text, prefix=f"{entry.filename}: ", **params
                                    )
                                    payload = repaired.encode("utf-8")
                                    if len(payload) > min(remaining, _MAX_3MF_PLATE_BYTES):
                                        raise ValueError("Repaired 3MF plate exceeds output limit")
                                    changes.extend(member_changes)
                                    remaining -= len(payload)
                                    output.writestr(member, payload)
                                    continue

                                size = 0
                                with output.open(member, "w") as target:
                                    while chunk := incoming.read(_3MF_COPY_CHUNK):
                                        size += len(chunk)
                                        if size > entry.file_size or len(chunk) > remaining:
                                            raise ValueError("3MF member exceeds output limit")
                                        remaining -= len(chunk)
                                        target.write(chunk)
                                if size != entry.file_size:
                                    raise ValueError("3MF member length does not match inventory")
                    staging.flush()
                    os.fsync(staging.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return changes


# ---------------------------------------------------------------------------
# Simulator adapter (the shared contract is duck-typed)
# ---------------------------------------------------------------------------


def _get(obj, names: tuple[str, ...], default=None):
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _normalise_verdict(value) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    upper = value.strip().upper()
    if upper in ("OK", "CLEAN", "GOOD", "PASSED", "PASS"):
        return "PASS"
    if upper in ("WARNING", "CAUTION", "WARN"):
        return "WARN"
    if upper in (
        "FAIL",
        "FAILED",
        "BLOCKED",
        "BLOCK",
        "ERROR",
        "CRITICAL",
        "FATAL",
    ):
        return "BLOCK"
    return upper


def _findings(result) -> list:
    value = _get(
        result,
        ("findings", "issues", "problems", "violations", "warnings"),
        [],
    )
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return [value]


def _verdict(result) -> str:
    explicit = _normalise_verdict(
        _get(result, ("verdict", "status", "decision", "result"), None)
    )
    if explicit:
        return explicit
    findings = _findings(result)
    severe = 0
    warnings = 0
    for finding in findings:
        severity = str(
            _get(
                finding,
                ("severity", "risk", "level", "kind", "type"),
                "warn",
            )
        ).lower()
        if severity in ("critical", "error", "block", "blocked", "fatal", "fail"):
            severe += 1
        else:
            warnings += 1
    if severe:
        return "BLOCK"
    if warnings:
        return "WARN"
    return "PASS"


def _preferred_source_form(simulate) -> str:
    try:
        parameters = list(inspect.signature(simulate).parameters.values())
    except (TypeError, ValueError):
        return "loaded"
    if not parameters:
        return "loaded"
    first = parameters[0]
    lowered = first.name.lower()
    if lowered in _PATH_LIKE_NAMES:
        return "path"
    if lowered in _MODEL_LIKE_NAMES:
        return "loaded"
    return "loaded"


def _invoke_simulate(fn, source, profile_id: str, dark_filament=None):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(source, profile_id)

    args: list = []
    kwargs: dict = {}
    positional_index = 0

    for parameter in signature.parameters.values():
        name = parameter.name.lower()
        if parameter.kind is parameter.VAR_POSITIONAL:
            break
        if parameter.kind is parameter.VAR_KEYWORD:
            continue

        if parameter.kind is parameter.POSITIONAL_ONLY:
            if positional_index == 0:
                args.append(source)
            elif name in _PROFILE_PARAM_NAMES:
                args.append(profile_id)
            positional_index += 1
            continue

        if name in _PROFILE_PARAM_NAMES:
            kwargs[parameter.name] = profile_id
            continue
        if name in _DARK_PARAM_NAMES:
            if dark_filament is not None:
                kwargs[parameter.name] = bool(dark_filament)
            continue
        if parameter.kind is parameter.KEYWORD_ONLY and name in _SOURCE_PARAM_NAMES:
            kwargs[parameter.name] = source
            continue
        if (
            positional_index == 0
            and parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        ):
            args.append(source)
            positional_index += 1

    return fn(*args, **kwargs)


def _simulate(path, profile_id: str, dark_filament=None):
    """Call the shared simulator contract, preferring a loaded model."""
    from .simulator import simulate

    model = None
    try:
        from .parser import load_gcode_or_3mf
    except (ImportError, AttributeError):
        load_gcode_or_3mf = None

    if load_gcode_or_3mf is not None:
        try:
            model = load_gcode_or_3mf(str(path))
        except TypeError:
            model = load_gcode_or_3mf(Path(str(path)))
        except (ImportError, AttributeError, NotImplementedError):
            model = None

    if _preferred_source_form(simulate) == "path":
        candidates = [str(path), model]
    else:
        candidates = [model, str(path)]

    last_error: Exception | None = None
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return _invoke_simulate(
                simulate, candidate, profile_id, dark_filament
            )
        except (TypeError, AttributeError) as error:
            last_error = error
            continue

    if last_error is not None:
        raise last_error
    return _invoke_simulate(simulate, str(path), profile_id, dark_filament)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fix_gcode(
    path: str | Path,
    output_path: str | Path | None = None,
    *,
    profile: str = "bambu_p2s",
    max_top_speed_mm_s: float = 80.0,
    min_layer_time_s: float = 6.0,
    min_polymer_flush_mm3: float = 700.0,
    max_vol_flow_pla: float = 20.0,
) -> FixReport:
    """Repair common pre-print hazards in a ``.gcode`` or ``.3mf`` file.

    The input file is never modified.  The repaired file is written next to the
    input as ``*_fixed.gcode`` or ``*_fixed.3mf`` unless ``output_path`` is
    given.  The shared simulator runs on both files so the report carries the
    before and after verdicts and finding counts.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(str(source))

    params = {
        "max_top_speed_mm_s": max(0.0, float(max_top_speed_mm_s)),
        "min_layer_time_s": max(0.0, float(min_layer_time_s)),
        "min_polymer_flush_mm3": max(0.0, float(min_polymer_flush_mm3)),
        "max_vol_flow_pla": max(0.0, float(max_vol_flow_pla)),
    }

    suffix = source.suffix.lower()
    if suffix == ".3mf":
        destination = (
            Path(output_path)
            if output_path is not None
            else source.with_name(f"{source.stem}_fixed.3mf")
        )
        writer = _fix_3mf_file
    elif suffix in (".gcode", ".gco", ".g"):
        destination = (
            Path(output_path)
            if output_path is not None
            else source.with_name(f"{source.stem}_fixed.gcode")
        )
        writer = _fix_gcode_file
    else:
        raise ValueError(
            f"unsupported input type {source.suffix!r}; expected .gcode or .3mf"
        )

    before = _simulate(source, profile)
    changes = writer(source, destination, **params)
    after = _simulate(destination, profile)

    before_verdict = _verdict(before)
    after_verdict = _verdict(after)
    return FixReport(
        ok=after_verdict == "PASS",
        output_path=str(destination),
        changes=changes,
        before_verdict=before_verdict,
        after_verdict=after_verdict,
        before_findings=len(_findings(before)),
        after_findings=len(_findings(after)),
    )
