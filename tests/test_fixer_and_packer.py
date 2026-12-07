"""Contract tests for the printguard auto-fixer and hollow-frame bed packer.

Covers: top-skin speed cap (<= 80 mm/s), layer cooling (>= 6 s), polymer flush
(>= 700 mm3), both .gcode and .3mf inputs, binary-STL inspection, cavity-aware
nesting, PETG Z-stacking, cost estimation, simulation diffs, batch runs, and the
admissibility gate exit codes (0 pass / 3 block).

Standard library only; skips with a clear reason while src/printguard is absent.
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
import math
import re
import struct
import zipfile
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


fixer = _require("printguard.fixer")
packer = _require("printguard.packer")
compare = _require("printguard.compare")
simulator = _require("printguard.simulator")

PROFILE = "generic_corexy_256"
BED = 256.0
CENTER = BED / 2.0
FILAMENT_AREA = 2.405
LAYER_HEIGHT = 0.2
LINE_WIDTH = 0.45

_MISSING = object()


# --------------------------------------------------------------------------
# accessors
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


def _call(fn, *args, **kwargs):
    """Call fn with only the keyword arguments its signature accepts."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return fn(*args, **kwargs)
    parameters = signature.parameters
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in parameters})


def _as_text(result):
    if isinstance(result, tuple) and result:
        return _as_text(result[0])
    if isinstance(result, bytes):
        return result.decode("utf-8", "replace")
    if isinstance(result, str):
        if result.lower().endswith((".gcode", ".txt")) and Path(result).exists():
            return Path(result).read_text(encoding="utf-8", errors="replace")
        return result
    for name in ("gcode", "text", "content", "source", "body", "output_path", "out_path"):
        value = _get(result, name, default=None)
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        if isinstance(value, (str, Path)):
            sval = str(value)
            if name in ("output_path", "out_path") and Path(sval).is_file():
                p = Path(sval)
                if p.suffix.lower() == ".3mf":
                    with zipfile.ZipFile(p) as zf:
                        return zf.read("Metadata/plate_1.gcode").decode("utf-8", "replace")
                return p.read_text(encoding="utf-8", errors="replace")
            return sval
    if isinstance(result, Path) or hasattr(result, "read_text"):
        return Path(result).read_text(encoding="utf-8", errors="replace")
    raise AssertionError(f"no gcode text on {type(result).__name__}")


def _as_bytes(result):
    if isinstance(result, tuple) and result:
        return _as_bytes(result[0])
    if isinstance(result, (bytes, bytearray)):
        return bytes(result)
    if isinstance(result, (str, Path)):
        path = Path(result)
        try:
            if path.is_file():
                return path.read_bytes()
        except OSError:  # pragma: no cover - long gcode strings
            return None
        return None
    for name in ("archive", "data", "bytes", "payload", "output", "output_path", "out_path"):
        value = _get(result, name, default=None)
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        if isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_file():
                return path.read_bytes()
    return None


def _numbers(obj, depth=4):
    found = []

    def walk(node, remaining):
        if remaining < 0:
            return
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            found.append(float(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value, remaining - 1)
        elif isinstance(node, (list, tuple, set)):
            for value in node:
                walk(value, remaining - 1)
        elif hasattr(node, "__dict__"):
            for value in vars(node).values():
                walk(value, remaining - 1)

    walk(obj, depth)
    return found


def _has_number(obj, target, tol):
    return any(abs(value - target) <= tol for value in _numbers(obj))


def _blob(obj):
    try:
        return json.dumps(obj, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return repr(obj)


# --------------------------------------------------------------------------
# synthetic G-code
# --------------------------------------------------------------------------
class Job:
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

    def raw(self, *lines):
        self.lines.extend(lines)

    def comment(self, value):
        self.lines.append(f"; {value}")

    def z(self, value, feed=600):
        self.lines.append(f"G1 Z{value:.3f} F{feed}")

    def travel(self, x, y, feed=6000):
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
        self.x, self.y = float(x), float(y)

    def line(self, x, y, feed=None, width=None, height=None):
        feed = self.feed if feed is None else float(feed)
        width = self.width if width is None else float(width)
        height = self.layer_height if height is None else float(height)
        distance = math.hypot(x - self.x, y - self.y)
        self.e += distance * width * height / FILAMENT_AREA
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

    def fill(self, size, step=8.0, cx=CENTER, cy=CENTER, feed=None):
        half = size / 2.0
        offset = -half + step / 2.0
        flip = False
        while offset < half:
            y = cy + offset
            a, b = cx - half + 2.0, cx + half - 2.0
            if flip:
                a, b = b, a
            self.travel(a, y)
            self.line(b, y, feed=feed)
            offset += step
            flip = not flip


def clean_cube(size=60.0, layers=8, feed=1200.0):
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


def defective_job():
    """Fast dark top skin + fast spire + low PLA/PETG flush (L125 ~ 300 mm3) in one job."""
    job = Job(feed=1200.0)
    job.raw("; filament_type = PLA", "; filament_type = PETG", "M620 S0A", "T0")
    job.raw("M620.10 A0 L125")
    for index in range(6):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(60.0, feed=1200.0)
    job.comment("TYPE:Top surface")
    job.fill(60.0, step=6.0, feed=12000.0)  # 200 mm/s dark skin
    job.z(15.0)
    job.comment("TYPE:Outer wall")
    job.square(2.0, feed=6000.0)            # ~0.08 s layer
    job.raw("M620 S1A", "T1", "M620.10 A1 L125")
    return job.text()


def blocking_job():
    """In-bounds extrusion plus an X=999 travel: a definite OUT_OF_BOUNDS FAIL."""
    job = Job(feed=1200.0)
    job.z(LAYER_HEIGHT)
    job.square(40.0, feed=1200.0)
    job.travel(999.0, CENTER)
    return job.text()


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


def _findings(result):
    return list(_get(result, "findings", "issues", "diagnostics"))


def _severity(finding):
    return str(_get(finding, "severity", "level", "status")).upper()


def _fail_count(result):
    return sum(1 for f in _findings(result) if _severity(f).startswith("FAIL"))


def _verdict(result):
    return str(_get(result, "verdict", "status", "result")).upper()


# --------------------------------------------------------------------------
# fixer
# --------------------------------------------------------------------------
def _fix(target, **kwargs):
    for name in ("fix_gcode", "fix", "autofix", "repair"):
        fn = getattr(fixer, name, None)
        if callable(fn):
            kwargs.setdefault("profile", PROFILE)
            return _call(fn, target, **kwargs)
    pytest.fail("printguard.fixer exposes no fix entrypoint")


F_RE = re.compile(r"[Ff]\s*(\d+(?:\.\d+)?)")
E_RE = re.compile(r"[Ee]\s*(-?\d+(?:\.\d+)?)")
L_RE = re.compile(r"[Ll]\s*(\d+(?:\.\d+)?)")


def _extruding_feeds(text):
    feeds = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("G1"):
            continue
        if E_RE.search(stripped) and F_RE.search(stripped):
            feeds.append(float(F_RE.search(stripped).group(1)))
    return feeds


def _top_skin_feeds(text):
    """Feedrates of extruding moves inside the ``; TYPE:Top surface`` region."""
    feeds = []
    active = False
    for line in text.splitlines():
        if "; TYPE:Top surface" in line:
            active = True
            continue
        if "; TYPE:" in line:
            active = False
            continue
        if not active:
            continue
        stripped = line.strip()
        if stripped.startswith("G1") and E_RE.search(stripped) and F_RE.search(stripped):
            feeds.append(float(F_RE.search(stripped).group(1)))
    return feeds


def _flush_volumes(text):
    volumes = []
    for line in text.splitlines():
        if "M620.10" in line:
            match = L_RE.search(line)
            if match:
                volumes.append(float(match.group(1)))
    if not volumes:
        volumes = [float(value) for value in L_RE.findall(text)]
    return volumes


def test_fix_caps_top_skin_feedrate(tmp_path):
    source = tmp_path / "skin.gcode"
    source.write_text(defective_job(), encoding="utf-8")

    fixed = _as_text(_fix(source))
    feeds = _top_skin_feeds(fixed)
    assert feeds, "fixed gcode must keep the ; TYPE:Top surface region"
    assert max(feeds) <= 80.0 * 60.0, f"top skin still runs at {max(feeds)} mm/min"


def test_fix_slows_tiny_spire_layers(tmp_path):
    source = tmp_path / "spire.gcode"
    source.write_text(defective_job(), encoding="utf-8")

    fixed = _as_text(_fix(source))
    before = _simulate(defective_job())
    after = _simulate(fixed)

    codes_after = {
        str(_get(f, "code", "kind", "id", "rule")).upper() for f in _findings(after)
    }
    cooling_solved = not any("SHORT_LAYER_COOL_TIME" in code for code in codes_after)
    adds_dwell = "G4" in fixed
    slows_extrusions = max(_extruding_feeds(fixed)) < max(_extruding_feeds(defective_job()))

    assert cooling_solved or (adds_dwell and slows_extrusions)
    assert _fail_count(after) <= _fail_count(before)


def test_fix_bumps_polymer_flush_volume(tmp_path):
    source = tmp_path / "flush.gcode"
    source.write_text(defective_job(), encoding="utf-8")

    fixed = _as_text(_fix(source))
    lengths = _flush_volumes(fixed)
    assert lengths, "fixed gcode must keep M620.10 flush commands"
    volumes = [v * FILAMENT_AREA for v in lengths]
    assert max(volumes) >= 700.0, f"flush volume still {max(volumes)} mm3 (L={max(lengths)})"


def test_fix_reduces_total_finding_count(tmp_path):
    source = tmp_path / "defective.gcode"
    source.write_text(defective_job(), encoding="utf-8")

    kwargs = {"dark_filament": True, "materials": ("PLA", "PETG")}
    before = _simulate(defective_job(), **kwargs)
    after = _simulate(_as_text(_fix(source)), **kwargs)
    assert len(_findings(after)) < len(_findings(before))


def test_fix_output_is_still_runnable_gcode(tmp_path):
    source = tmp_path / "clean.gcode"
    source.write_text(clean_cube(), encoding="utf-8")
    fixed = _as_text(_fix(source))
    assert fixed.strip()
    assert "G1" in fixed and "G92" in fixed
    assert _verdict(_simulate(fixed)) in {"PASS", "WARN"}


THREEMF_STATIC = {
    "[Content_Types].xml": (
        '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/'
        'package/2006/content-types"><Default Extension="rels" ContentType='
        '"application/vnd.openxmlformats-package.relationships+xml"/><Default '
        'Extension="model" ContentType="application/vnd.ms-package.'
        '3dmanufacturing-3dmodel+xml"/><Default Extension="gcode" '
        'ContentType="text/x.gcode"/></Types>'
    ),
    "_rels/.rels": (
        '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/'
        'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" '
        'Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/'
        '3dmodel"/></Relationships>'
    ),
    "3D/3dmodel.model": (
        '<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.'
        'microsoft.com/3dmanufacturing/core/2015/02"><resources/><build/></model>'
    ),
}


def _write_3mf(path, gcode):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for arcname, payload in THREEMF_STATIC.items():
            archive.writestr(arcname, payload)
        archive.writestr("Metadata/plate_1.gcode", gcode)
        archive.writestr("Metadata/plate_1.json", '{"nozzle_diameter": 0.4}')
    return path


def test_fix_preserves_3mf_archive_structure(tmp_path):
    source = _write_3mf(tmp_path / "defective.3mf", defective_job())
    out = tmp_path / "fixed.3mf"

    result = _fix(source, output_path=str(out))
    data = None
    if out.exists():
        data = out.read_bytes()
    if data is None:
        data = _as_bytes(result)
    assert data is not None, "fixing a .3mf must yield an archive (bytes or file)"
    assert data[:2] == b"PK", "fixed .3mf must be a ZIP archive"

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        assert "Metadata/plate_1.gcode" in names
        assert "Metadata/plate_1.json" in names, "unrelated archive members preserved"
        assert archive.read("Metadata/plate_1.gcode").strip()


# --------------------------------------------------------------------------
# binary STL fixtures
# --------------------------------------------------------------------------
def _box_mesh(x0, y0, z0, x1, y1, z1):
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    triangles = []
    for a, b, c, d in faces:
        triangles.append((v[a], v[b], v[c]))
        triangles.append((v[a], v[c], v[d]))
    return triangles


def _frame_mesh(outer=200.0, wall=8.0, height=32.0):
    triangles = []
    triangles += _box_mesh(0, 0, 0, outer, wall, height)
    triangles += _box_mesh(0, outer - wall, 0, outer, outer, height)
    triangles += _box_mesh(0, wall, 0, wall, outer - wall, height)
    triangles += _box_mesh(outer - wall, wall, 0, outer, outer - wall, height)
    return triangles


def _write_stl(path, triangles, name=b"printguard-test"):
    with open(path, "wb") as handle:
        handle.write(name.ljust(80, b" ")[:80])
        handle.write(struct.pack("<I", len(triangles)))
        for triangle in triangles:
            handle.write(struct.pack("<3f", 0.0, 0.0, 0.0))
            for point in triangle:
                handle.write(struct.pack("<3f", *[float(c) for c in point]))
            handle.write(struct.pack("<H", 0))
    return path


def _frame(tmp_path, outer=200.0, wall=8.0, height=32.0, name="frame.stl"):
    return _write_stl(tmp_path / name, _frame_mesh(outer, wall, height))


def _box(tmp_path, sx, sy, sz, name="part.stl"):
    return _write_stl(tmp_path / name, _box_mesh(0, 0, 0, sx, sy, sz))


def _plates(result):
    plates = _get(result, "plates", "layouts", "sheets", default=None)
    if plates is None and isinstance(result, (list, tuple)):
        plates = result
    assert plates is not None, f"pack result has no plates: {_blob(result)[:300]}"
    return list(plates)


def _pack(paths, **kwargs):
    fn = packer.pack_parts
    kwargs.setdefault("profile", PROFILE)
    try:
        return _call(fn, list(paths), **kwargs)
    except TypeError:
        infos = [_call(packer.inspect_stl, path) for path in paths]
        return _call(fn, infos, **kwargs)


# --------------------------------------------------------------------------
# inspector
# --------------------------------------------------------------------------
def test_inspect_stl_detects_hollow_frame_and_cavity(tmp_path):
    frame = _frame(tmp_path)
    info = _call(packer.inspect_stl, frame)

    assert _has_number(info, 200.0, 2.0), "outer footprint must be 200 mm"
    assert _has_number(info, 184.0, 2.0), "cavity must be 184 mm"
    assert _has_number(info, 32.0, 1.0), "frame height must be 32 mm"

    hollow_flags = []
    for key, value in (info.items() if isinstance(info, dict) else vars(info).items()):
        if "hollow" in str(key).lower() or "cavity" in str(key).lower():
            hollow_flags.append(value)
    if hollow_flags:
        assert any(bool(value) for value in hollow_flags), "frame must read as hollow"


def test_inspect_stl_measures_solid_insert(tmp_path):
    insert = _box(tmp_path, 74.0, 105.0, 76.0, name="insert.stl")
    info = _call(packer.inspect_stl, insert)
    assert _has_number(info, 74.0, 1.0)
    assert _has_number(info, 105.0, 1.0)
    assert _has_number(info, 76.0, 1.0)


# --------------------------------------------------------------------------
# packer
# --------------------------------------------------------------------------
def test_pack_nests_tall_insert_inside_hollow_frame(tmp_path):
    frame = _frame(tmp_path)
    insert = _box(tmp_path, 74.0, 105.0, 76.0, name="insert.stl")

    result = _pack([frame, insert])
    plates = _plates(result)
    assert len(plates) == 1, "74x105 insert must nest inside the 184x184 cavity"


def test_pack_refuses_oversized_slab_in_cavity(tmp_path):
    frame = _frame(tmp_path, outer=200.0, wall=6.0, height=32.0, name="frame188.stl")
    slab = _box(tmp_path, 189.0, 100.0, 3.0, name="slab189.stl")

    result = _pack([frame, slab])
    assert len(_plates(result)) == 2, "a 189 mm slab cannot sit in a 188 mm cavity"


def test_pack_petg_z_stacks_flat_slabs(tmp_path):
    first = _box(tmp_path, 150.0, 100.0, 4.0, name="slab_a.stl")
    second = _box(tmp_path, 150.0, 100.0, 4.0, name="slab_b.stl")

    result = _pack([first, second])
    assert len(_plates(result)) == 1, "two flat slabs must fit one bed plate"

    options = _get(result, "z_stack_options", "stack_options", default=None)
    assert options, "flat slabs must produce PETG Z-stack options"
    options = list(options)
    assert any(
        str(_get(option, "release_material", default="")).upper() == "PETG"
        for option in options
    ), "every Z-stack option releases with PETG"

    combined = [
        option for option in options if str(_get(option, "kind", default="")) == "combined"
    ]
    if combined:
        parts = _get(combined[0], "parts", "names", default=[])
        assert len(list(parts)) == 2, "combined option must cover both slabs"


# --------------------------------------------------------------------------
# cost, diff, batch, gate
# --------------------------------------------------------------------------
def _cost_value(result):
    for name in (
        "total_cost_usd",
        "total_cost",
        "total",
        "cost",
        "price",
        "usd",
        "total_usd",
    ):
        value = _get(result, name, default=None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    positives = [value for value in _numbers(result) if value > 0]
    assert positives, f"no cost value in {_blob(result)[:300]}"
    return max(positives)


def test_estimate_cost_returns_positive_breakdown():
    cost = _call(compare.estimate_cost, _simulate(clean_cube()))
    assert float(_get(cost, "total_cost_usd", "total_cost")) > 0
    assert float(_get(cost, "total_g", "total_filament_g")) > 0
    assert 0.0 <= float(_get(cost, "purge_pct", default=0.0)) <= 100.0
    assert _blob(cost).strip()


def test_estimate_cost_accepts_gcode_text():
    cost = _call(compare.estimate_cost, clean_cube())
    assert _cost_value(cost) > 0


def test_diff_simulations_reports_new_finding():
    clean = _simulate(clean_cube())
    dirty = _simulate(defective_job())
    diff = _call(compare.diff_simulations, clean, dirty)
    blob = _blob(diff).upper()
    assert "TOP_SKIN_RIPPLE" in blob or "SHORT_LAYER_COOL_TIME" in blob or "LOW_FLUSH" in blob


def test_diff_simulations_identical_runs_are_empty():
    clean = _simulate(clean_cube())
    diff = _call(compare.diff_simulations, clean, _simulate(clean_cube()))
    added = _get(diff, "added", "new_findings", "introduced", default=None)
    if added is not None:
        assert len(list(added)) == 0


def test_batch_simulate_preserves_order_and_verdicts(tmp_path):
    texts = [clean_cube(), blocking_job()]
    try:
        results = _call(compare.batch_simulate, texts, profile=PROFILE)
    except TypeError:
        paths = []
        for index, text in enumerate(texts):
            path = tmp_path / f"batch_{index}.gcode"
            path.write_text(text, encoding="utf-8")
            paths.append(path)
        results = _call(compare.batch_simulate, paths, profile=PROFILE)

    if isinstance(results, dict):
        results = _get(results, "results", "items", "simulations", "files")
    results = list(results)
    assert len(results) == 2
    assert _verdict(results[0]) == "PASS"
    assert _verdict(results[1]) in {"FAIL", "BLOCK"}


def _exit_code(result):
    if isinstance(result, bool):
        return int(result)
    if isinstance(result, int):
        return result
    if isinstance(result, tuple) and result and isinstance(result[0], int):
        return result[0]
    for name in ("exit_code", "code", "status", "verdict"):
        value = _get(result, name, default=None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            upper = value.strip().upper()
            if upper in {"PASS", "OK", "ALLOW", "ADMISSIBLE"}:
                return 0
            if upper in {"BLOCK", "BLOCKED", "FAIL", "DENY", "INADMISSIBLE"}:
                return 3
    raise AssertionError(f"no exit code in {_blob(result)[:300]}")


def test_admissibility_gate_passes_clean_job():
    assert _exit_code(_call(compare.admissibility_gate, _simulate(clean_cube()))) == 0


def test_admissibility_gate_blocks_defective_job():
    assert _exit_code(_call(compare.admissibility_gate, _simulate(blocking_job()))) == 3
