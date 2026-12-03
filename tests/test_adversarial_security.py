"""Adversarial security and robustness tests for PrintGuard.

These tests attack the two untrusted-input boundaries the package exposes:

* the ``.3mf``/ZIP loader (:func:`printguard.parser.load_gcode_or_3mf`), and
* the HTML inspector (:func:`printguard.visualize.render_html_inspector`),

plus the profile lookup, the repair output path, and the Colab notebook that
ships with the repository.

Everything is standard library plus pytest.  No private host paths are
referenced: the repository root is derived from ``__file__`` and every write
target comes from ``tmp_path``.

While ``src/printguard`` is absent the module skips with an explicit reason, so
a bare checkout stays green and the suite arms itself the moment the package
lands on ``sys.path`` (CI uses ``PYTHONPATH=src``).
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import re
import struct
import tracemalloc
import zipfile
import zlib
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


parser = _require("printguard.parser")
simulator = _require("printguard.simulator")
visualize = _require("printguard.visualize")
profiles = _require("printguard.profiles")
fixer = _require("printguard.fixer")
cli = _require("printguard.cli")

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_REL = "colab/PrintGuard_Quickstart.ipynb"

#: A single-shot payload that tries to break out of a ``<script>`` element and
#: then inject an event handler.  Any unescaped copy of this is a stored XSS.
XSS = "</script><script>alert('xss')</script><img src=x onerror=alert(1)>"

#: Valid model gcode used as the in-archive payload for attack fixtures.
BENIGN_GCODE = (
    "; HEADER\n"
    "M82\n"
    "G90\n"
    "G92 E0\n"
    "G1 Z0.2 F600\n"
    "G1 X10 Y10 F3000\n"
    "G1 X40 Y10 E1.0 F1200\n"
    "G1 X40 Y40 E2.0 F1200\n"
)

#: 200_000 bytes of compressible gcode: tiny on disk, large in memory.
BOMB_PAYLOAD = ("G1 X1 Y1\n" * 25_000)[:200_000]


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_3mf(path, members, *, compression=zipfile.ZIP_DEFLATED):
    """Write a ZIP archive at ``path`` from ``(name, payload)`` pairs."""

    path = Path(path)
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, payload in members:
            archive.writestr(name, payload)
    return path


def _plate_archive(path, gcode=BENIGN_GCODE, *, extra=()):
    """A well-formed 3MF: a plate gcode entry, plus optional hostile entries."""

    members = [("Metadata/plate_1.gcode", gcode), *extra]
    return _make_3mf(path, members)


def _raw_deflate(payload: bytes) -> bytes:
    """Deflate ``payload`` as a raw stream, which is what a ZIP entry stores."""

    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    return compressor.compress(payload) + compressor.flush()


def _forge_zip(name: str, payload: bytes, declared_size: int) -> bytes:
    """Build a one-entry ZIP whose central directory lies about the size.

    ``zipfile`` trusts the central-directory ``file_size`` for bookkeeping, so a
    forged value makes the declared-size guard pass even though the member
    decompresses far beyond ``declared_size``.  This exercises the defence that
    sits behind the declared-size check.
    """

    name_bytes = name.encode("utf-8")
    compressed = _raw_deflate(payload)
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    local = struct.pack(
        "<IHHHHHIIIHH",
        0x04034B50,  # local file header signature
        20,  # version needed
        0,  # flags
        8,  # deflate
        0,  # mod time
        0,  # mod date
        crc,
        len(compressed),
        declared_size,
        len(name_bytes),
        0,  # extra length
    )
    local += name_bytes + compressed

    central = struct.pack(
        "<IHHHHHHIIIHHHHHII",
        0x02014B50,  # central directory signature
        20,  # version made by
        20,  # version needed
        0,
        8,
        0,
        0,
        crc,
        len(compressed),
        declared_size,
        len(name_bytes),
        0,  # extra length
        0,  # comment length
        0,  # disk number
        0,  # internal attrs
        0,  # external attrs
        0,  # local header offset
    )
    central += name_bytes

    end = struct.pack(
        "<IHHHHIIH",
        0x06054B50,  # end of central directory signature
        0,
        0,
        1,  # entries on this disk
        1,  # entries total
        len(central),
        len(local),
        0,  # comment length
    )
    return local + central + end


def _tree(root: Path) -> set[str]:
    """Every path under ``root`` as a relative string, for before/after diffs."""

    return {str(p.relative_to(root)) for p in root.rglob("*")}


def _codes(result) -> set[str]:
    return {finding.code for finding in result.findings}


# ---------------------------------------------------------------------------
# 1. Zip-slip: hostile archive member names
# ---------------------------------------------------------------------------

TRAVERSAL_MEMBERS = (
    "../../evil.txt",
    "../../../evil.txt",
    "Metadata/../../../plate_1.gcode",
    "..\\..\\evil.txt",
    "a/b/../../../evil.txt",
    "/etc/passwd",
    "//server/share/evil.txt",
    "C:/evil.txt",
    "c:\\windows\\evil.txt",
)


@pytest.mark.parametrize("hostile", TRAVERSAL_MEMBERS)
def test_zip_slip_member_is_rejected(tmp_path, hostile):
    """A traversal, absolute, or drive-letter member must raise ValueError."""

    work = tmp_path / "a" / "b" / "work"
    work.mkdir(parents=True)
    archive = _make_3mf(
        work / "attack.3mf",
        [("Metadata/plate_1.gcode", BENIGN_GCODE), (hostile, "pwned")],
    )

    with pytest.raises(ValueError) as excinfo:
        parser.load_gcode_or_3mf(archive)

    message = str(excinfo.value).lower()
    assert message, "refusal must carry a reason"
    assert "unsafe" in message or "archive" in message, message

    # The hostile member name must never materialise on disk.
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "a" / "evil.txt").exists()
    assert not (tmp_path / "a" / "b" / "a" / "evil.txt").exists()


def test_zip_slip_never_writes_anything(tmp_path):
    """The loader is read-only: a refused archive leaves the tree unchanged."""

    work = tmp_path / "work"
    work.mkdir()
    archive = _make_3mf(
        work / "attack.3mf",
        [
            ("Metadata/plate_1.gcode", BENIGN_GCODE),
            ("../../evil.txt", "pwned"),
        ],
    )

    before = _tree(tmp_path)
    with pytest.raises(ValueError):
        parser.load_gcode_or_3mf(archive)
    after = _tree(tmp_path)

    assert after == before, f"loader created paths: {sorted(after - before)}"


def test_zip_slip_bytes_input_is_rejected(tmp_path):
    """The same guard applies when the archive arrives as raw bytes."""

    archive = _make_3mf(
        tmp_path / "attack.3mf",
        [
            ("Metadata/plate_1.gcode", BENIGN_GCODE),
            ("Metadata/../../../../evil.txt", "pwned"),
        ],
    )
    with pytest.raises(ValueError):
        parser.load_gcode_or_3mf(archive.read_bytes())


def test_zip_slip_disguised_as_gcode_is_rejected(tmp_path):
    """A ZIP wearing a ``.gcode`` extension must still be inspected."""

    archive = _make_3mf(
        tmp_path / "disguised.gcode",
        [
            ("Metadata/plate_1.gcode", BENIGN_GCODE),
            ("../evil.txt", "pwned"),
        ],
    )
    with pytest.raises(ValueError):
        parser.load_gcode_or_3mf(archive)


def test_valid_3mf_still_loads(tmp_path):
    """Negative control: the guards must not reject a well-formed archive."""

    archive = _plate_archive(tmp_path / "good.3mf")
    parsed = parser.load_gcode_or_3mf(archive)

    assert parsed.moves, "a valid archive must still parse"
    assert parsed.source_name == "good.3mf"


# ---------------------------------------------------------------------------
# 2. Zip bombs: declared size and actual expansion
# ---------------------------------------------------------------------------


def test_zip_bomb_declared_size_is_refused_before_any_decompression(
    tmp_path, monkeypatch
):
    """A 200 KB member over a 50 KB cap is refused without opening the entry."""

    archive = _plate_archive(tmp_path / "bomb.3mf", gcode=BOMB_PAYLOAD)
    # Prove the fixture is a real compression bomb, not plain text.
    assert archive.stat().st_size < 10_000, "fixture must compress hard"
    assert len(BOMB_PAYLOAD) == 200_000

    opened: list[tuple] = []
    real_open = zipfile.ZipFile.open

    def spy(self, *args, **kwargs):
        opened.append(args)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy)

    with pytest.raises(ValueError) as excinfo:
        parser.load_gcode_or_3mf(archive, max_uncompressed_bytes=50_000)

    assert "limit" in str(excinfo.value).lower()
    assert opened == [], (
        "the oversized entry was opened for decompression; the declared-size "
        "guard must refuse before any bytes are inflated"
    )


def test_zip_bomb_lying_central_directory_is_refused(tmp_path):
    """A forged small size cannot smuggle a 200 KB expansion past the cap.

    The declared-size guard passes because the central directory claims 10
    bytes.  The streamed read / CRC then refuses the entry, so no unbounded
    buffer is produced and the loader never returns a parsed result.
    """

    payload = BOMB_PAYLOAD.encode("utf-8")
    archive = tmp_path / "liar.3mf"
    archive.write_bytes(_forge_zip("Metadata/plate_1.gcode", payload, 10))

    with pytest.raises((ValueError, zipfile.BadZipFile)):
        parser.load_gcode_or_3mf(archive, max_uncompressed_bytes=50_000)


def test_zip_bomb_loads_when_the_cap_is_raised(tmp_path):
    """Negative control: the same archive is fine under a generous cap."""

    archive = _plate_archive(tmp_path / "bomb.3mf", gcode=BOMB_PAYLOAD)
    parsed = parser.load_gcode_or_3mf(archive, max_uncompressed_bytes=1_000_000)

    assert parsed.moves, "a generous cap must allow the same archive through"


# ---------------------------------------------------------------------------
# 3. Missing / malformed input
# ---------------------------------------------------------------------------


def test_archive_without_gcode_entry_is_rejected(tmp_path):
    archive = _make_3mf(
        tmp_path / "no-plate.3mf",
        [("Metadata/plate_1.json", "{}"), ("3D/3dmodel.model", "<model/>")],
    )
    with pytest.raises(ValueError) as excinfo:
        parser.load_gcode_or_3mf(archive)
    assert ".gcode" in str(excinfo.value).lower()


def test_empty_archive_is_rejected(tmp_path):
    archive = tmp_path / "empty.3mf"
    with zipfile.ZipFile(archive, "w"):
        pass
    with pytest.raises(ValueError):
        parser.load_gcode_or_3mf(archive)


def test_non_zip_fake_3mf_is_rejected(tmp_path):
    """A text file named ``.3mf`` must not leak a raw ``BadZipFile`` traceback."""

    archive = tmp_path / "fake.3mf"
    archive.write_text("PK-ish garbage, but not a ZIP archive\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        parser.load_gcode_or_3mf(archive)
    assert "zip" in str(excinfo.value).lower()


def test_empty_string_is_handled_without_unhandled_traceback():
    """``""`` must either raise a typed error or parse to an empty result.

    It must never escape as an unhandled exception.  The documented behaviour
    today is a graceful empty parse with a warning, so both outcomes are
    accepted and the concrete one is asserted.
    """

    try:
        result = parser.load_gcode_or_3mf("")
    except (ValueError, FileNotFoundError):
        return
    except Exception as exc:  # noqa: BLE001 - the point is to catch the type
        pytest.fail(
            f"empty string raised {type(exc).__name__}: {exc!r}; "
            "expected ValueError/FileNotFoundError or an empty parse"
        )

    assert isinstance(result, parser.ParsedGcode)
    assert result.moves == []
    assert result.warnings, "an empty parse must report a warning"


def test_empty_bytes_is_handled_without_unhandled_traceback():
    try:
        result = parser.load_gcode_or_3mf(b"")
    except (ValueError, FileNotFoundError):
        return
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"empty bytes raised {type(exc).__name__}: {exc!r}")

    assert isinstance(result, parser.ParsedGcode)
    assert result.moves == []


# ---------------------------------------------------------------------------
# 4. Stored XSS in the HTML inspector
# ---------------------------------------------------------------------------


def _render(sim, path, **kwargs):
    written = visualize.render_html_inspector(sim, str(path), **kwargs)
    return Path(written).read_text(encoding="utf-8")


def _assert_no_unescaped_injection(html: str, *, baseline_scripts: int):
    lowered = html.lower()
    assert XSS not in html, "raw attack payload leaked into the document"
    assert "<script>alert" not in lowered, "an injected <script> survived"
    assert "</script><script>" not in lowered, "script-element breakout survived"
    assert "<img src=x onerror" not in lowered, "injected <img> survived"
    assert html.count("<script") == baseline_scripts, (
        "injection changed the number of <script> elements "
        f"({html.count('<script')} != {baseline_scripts})"
    )
    # The payload must nevertheless be visible, safely encoded, in both the
    # markup-escaped slots and the JSON payload.
    assert "&lt;script&gt;" in html, "markup escaping did not run"
    assert "\\u003cscript" in html, "JSON payload did not escape '<'"


def test_html_inspector_escapes_xss_in_source_name(tmp_path):
    clean = simulator.simulate(BENIGN_GCODE)
    baseline = _render(clean, tmp_path / "clean.html").count("<script")

    evil = simulator.simulate(BENIGN_GCODE)
    evil.source_name = XSS
    html = _render(evil, tmp_path / "evil.html")

    _assert_no_unescaped_injection(html, baseline_scripts=baseline)


def test_html_inspector_escapes_xss_in_title(tmp_path):
    clean = simulator.simulate(BENIGN_GCODE)
    baseline = _render(clean, tmp_path / "clean.html").count("<script")

    evil = simulator.simulate(BENIGN_GCODE)
    html = _render(evil, tmp_path / "evil-title.html", title=XSS)

    _assert_no_unescaped_injection(html, baseline_scripts=baseline)


def test_html_inspector_escapes_type_metadata_and_finding_text(tmp_path):
    """``; TYPE:`` metadata and finding prose reach the page only escaped."""

    gcode = "\n".join(
        [
            f"; TYPE:{XSS}",
            "M82",
            "G90",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "G1 X40 Y10 E1.0 F1200",
            "G1 X40 Y40 E2.0 F1200",
            "",
        ]
    )

    clean = simulator.simulate(BENIGN_GCODE)
    baseline = _render(clean, tmp_path / "clean.html").count("<script")

    evil = simulator.simulate(gcode)
    evil.source_name = XSS
    # Feature text is not echoed into a message today; force it through the
    # finding path so the JSON payload is exercised with hostile prose.
    evil.findings.append(
        simulator.Finding(
            code="TOP_SKIN_RIPPLE",
            severity="WARN",
            layer=1,
            x_mm=1.0,
            y_mm=1.0,
            z_mm=0.2,
            message=XSS,
            suggestion=XSS,
        )
    )
    html = _render(evil, tmp_path / "evil-meta.html")

    _assert_no_unescaped_injection(html, baseline_scripts=baseline)

    # The embedded payload must be inert JSON, not executable markup.
    assert 'type="application/json"' in html
    payload_match = re.search(
        r'<script id="pg-data" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    assert payload_match is not None, "inspector must embed a JSON payload"
    embedded = payload_match.group(1)
    assert "<" not in embedded, "JSON payload still contains a literal '<'"
    parsed = json.loads(embedded)
    assert parsed["meta"]["source"] == XSS


# ---------------------------------------------------------------------------
# 5. Toxic numbers: NaN / Inf / absurd finite coordinates
# ---------------------------------------------------------------------------

NON_FINITE_LINES = (
    "G1 XNaN Y10 Z0.2 E1.0",
    "G1 X10 YInf Z0.2 E1.0",
    "G1 X10 Y10 Z-inf E1.0",
    "G1 X10 Y10 Z0.2 E1.0 FNaN",
    "G1 X10 Y10 E+inf",
    "G1 X-nan Y10 E1.0",
    "G2 X10 Y10 I1 J1 E1.0 Finf",
    # float("1e309") overflows to inf, so the isfinite guard must catch it.
    "G1 X1e309 Y10 E1.0",
)


@pytest.mark.parametrize("line", NON_FINITE_LINES)
def test_non_finite_tokens_are_rejected(line):
    with pytest.raises(ValueError) as excinfo:
        parser.parse_gcode(line)
    assert "finite" in str(excinfo.value).lower()


@pytest.mark.parametrize("line", NON_FINITE_LINES)
def test_non_finite_tokens_are_rejected_by_the_loader(line):
    with pytest.raises(ValueError):
        parser.load_gcode_or_3mf(line)


def test_out_of_bounds_travel_is_flagged_without_crashing(tmp_path):
    """``G1 X-99999 Y999999 F0`` must flag OUT_OF_BOUNDS, not explode."""

    result = simulator.simulate("M82\nG90\nG1 X-99999 Y999999 F0\n")

    assert "OUT_OF_BOUNDS" in _codes(result)
    assert result.verdict == "FAIL"
    # Strict JSON: no NaN/Inf may leak into a report or the HTML payload.
    json.dumps(result.to_dict(include_grid=True, include_trace=True), allow_nan=False)

    png = visualize.render_heatmap_png(result, tmp_path / "toxic.png")
    assert Path(png).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    html = _render(result, tmp_path / "toxic.html")
    assert "<canvas" in html.lower()


def test_huge_finite_z_is_flagged_without_crashing():
    """Z=1e9 is finite, so it must reach the bounds check cleanly."""

    result = simulator.simulate("M82\nG90\nG1 Z1e9\n")

    assert "OUT_OF_BOUNDS" in _codes(result)
    for finding in result.findings:
        for value in (finding.x_mm, finding.y_mm, finding.z_mm):
            assert value is None or math.isfinite(value)


def test_extreme_finite_coordinates_do_not_crash_the_grid():
    """KNOWN GAP: coordinates whose squared distance overflows.

    ``1e200`` is finite, so the parser accepts it, but ``dx*dx + dy*dy``
    overflows to ``inf`` and ``distance`` becomes ``inf``.  The simulator then
    raises ``OverflowError`` at ``simulator.py:721`` (``int(distance / 2.0)``
    in the floating-extrusion sub-sampling).  ``_HeightMap.raster`` has the
    same class of bug one step later (``int(distance / res)``).

    The toxic-number contract allows only "ValueError" or a clean
    ``OUT_OF_BOUNDS`` finding, so an untyped ``OverflowError`` is a defect.
    ``src/`` is out of scope for this suite; the fix is to clamp or reject the
    span before converting ``inf`` to ``int``.
    """

    line = "M82\nG90\nG1 X1e200 Y1e200 E1.0 F1200\n"

    try:
        result = simulator.simulate(line)
    except ValueError:
        return  # acceptable: a typed rejection
    except Exception as exc:  # noqa: BLE001 - we are asserting the type
        pytest.fail(
            "extreme finite coordinates escaped as "
            f"{type(exc).__name__}: {exc!r}; expected ValueError or a clean "
            "OUT_OF_BOUNDS finding (crash at simulator.py:721, "
            "int(distance / 2.0) with distance == inf)"
        )

    assert "OUT_OF_BOUNDS" in _codes(result), (
        "an in-bounds-shaped but unreachable move must be flagged"
    )


# ---------------------------------------------------------------------------
# 6. Invalid profile and repair output paths
# ---------------------------------------------------------------------------


def test_unknown_profile_raises_key_error_cleanly():
    with pytest.raises(KeyError) as excinfo:
        profiles.get_profile("nonexistent")

    message = str(excinfo.value)
    assert "nonexistent" in message
    assert "available" in message.lower()
    # The help text names profiles, never a filesystem location.
    assert "/" not in message, "error message leaked a path"


def test_unknown_profile_fails_simulate_with_key_error():
    with pytest.raises(KeyError):
        simulator.simulate(BENIGN_GCODE, profile="nonexistent")


def test_repair_output_with_parent_segments_stays_inside_tmp(tmp_path):
    """An explicit ``-o`` path containing ``..`` resolves cleanly under tmp."""

    source = tmp_path / "part.gcode"
    source.write_text(BENIGN_GCODE, encoding="utf-8")
    original = source.read_bytes()

    target = tmp_path / "sub" / ".." / "escaped.gcode"
    report = fixer.fix_gcode(source, target)

    written = Path(report.output_path)
    assert written.exists()
    resolved = written.resolve()
    assert resolved.parent == tmp_path.resolve(), (
        f"repair output escaped tmp: {resolved}"
    )
    assert source.read_bytes() == original, "the input must never be modified"


def test_repair_missing_input_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        fixer.fix_gcode(tmp_path / "missing.gcode", tmp_path / "out.gcode")


def test_repair_unsupported_extension_raises_value_error(tmp_path):
    source = tmp_path / "part.stl"
    source.write_text("solid part\nendsolid part\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        fixer.fix_gcode(source, tmp_path / "out.gcode")
    assert "unsupported" in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# 7. Colab notebook integrity and README badge
# ---------------------------------------------------------------------------


def _strip_magics(source: str) -> tuple[str, bool]:
    """Blank shell/IPython magic lines, reporting whether the cell is magic-only.

    A cell that begins with ``%%`` is a cell magic and holds no Python at all,
    so it is reported as non-Python and skipped by the parser.
    """

    lines = source.splitlines()
    first = next((line.strip() for line in lines if line.strip()), "")
    if first.startswith("%%"):
        return "", True

    cleaned = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            cleaned.append("")  # keep line numbers stable, drop the magic
        else:
            cleaned.append(line)
    return "\n".join(cleaned), False


def test_colab_notebook_is_nbformat_4_and_parses_as_python():
    notebook_path = REPO_ROOT / NOTEBOOK_REL
    if not notebook_path.exists():  # pragma: no cover - trimmed checkout
        pytest.skip(f"{NOTEBOOK_REL} is not present in this checkout")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    assert notebook.get("nbformat") == 4, (
        f"notebook must be nbformat 4, got {notebook.get('nbformat')!r}"
    )
    assert isinstance(notebook.get("nbformat_minor"), int)
    cells = notebook.get("cells")
    assert isinstance(cells, list) and cells, "notebook has no cells"

    code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
    assert code_cells, "notebook has no code cells"

    failures: list[str] = []
    python_cells = 0
    cell_magics = 0

    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw = cell.get("source", "")
        source = raw if isinstance(raw, str) else "".join(raw)

        code, is_cell_magic = _strip_magics(source)
        if is_cell_magic:
            cell_magics += 1
            continue
        python_cells += 1
        try:
            ast.parse(code, filename=f"notebook:cell{index}")
        except SyntaxError as exc:
            failures.append(
                f"cell {index}: {exc.msg} at line {exc.lineno}: {exc.text!r}"
            )

    assert failures == [], "code cells failed to parse:\n" + "\n".join(failures)
    assert python_cells > 0, "no Python code cell was checked"


def test_readme_colab_badge_targets_the_notebook_without_private_paths():
    readme_path = REPO_ROOT / "README.md"
    if not readme_path.exists():  # pragma: no cover - trimmed checkout
        pytest.skip("README.md is not present in this checkout")

    text = readme_path.read_text(encoding="utf-8")

    badge_urls = re.findall(
        r"https://colab\.research\.google\.com/github/[^\s)\"'<>]+", text
    )
    assert badge_urls, "README has no Open-in-Colab badge URL"
    assert len(badge_urls) == 1, f"ambiguous Colab badges: {badge_urls}"

    url = badge_urls[0]
    assert url.startswith("https://colab.research.google.com/github/")
    assert url.endswith(NOTEBOOK_REL), (
        f"badge must point at {NOTEBOOK_REL}, got {url!r}"
    )
    assert "colab-badge.svg" in text, "Open-in-Colab badge image is missing"

    assert "/Users/" not in text, "README leaks a private home path"
    assert "10.0.0." not in text, "README leaks a private network address"
    assert "/Users/" not in url and "10.0.0." not in url


# ---------------------------------------------------------------------------
# 8. CLI boundary: oversized payloads & path-traversal archives
# ---------------------------------------------------------------------------


def _run_cli_bounded(argv: list[str], capsys) -> tuple[int, str, int]:
    """Execute ``cli.main(argv)`` under ``tracemalloc`` and return ``(rc, out, peak)``."""

    tracemalloc.start()
    try:
        rc = int(cli.main(argv))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    captured = capsys.readouterr()
    return rc, captured.out + captured.err, peak


def test_cli_rejects_oversized_declared_3mf_without_expanding_memory(tmp_path, capsys):
    forged = tmp_path / "huge_declared.3mf"
    forged.write_bytes(
        _forge_zip(
            "Metadata/plate_1.gcode",
            BENIGN_GCODE.encode("utf-8"),
            parser.MAX_UNCOMPRESSED_BYTES + 1024,
        )
    )
    refused_out = tmp_path / "should_not_exist.3mf"

    rc_sim, out_sim, peak_sim = _run_cli_bounded(["sim", str(forged), "--json"], capsys)
    rc_gate, out_gate, peak_gate = _run_cli_bounded(["gate", str(forged), "--json"], capsys)
    rc_fix, out_fix, peak_fix = _run_cli_bounded(
        ["fix", str(forged), "-o", str(refused_out), "--json"], capsys
    )

    assert rc_sim == 2 and json.loads(out_sim)["ok"] is False
    assert rc_gate == 2 and json.loads(out_gate)["exit_code"] == 2
    assert rc_fix == 2 and json.loads(out_fix)["ok"] is False
    assert "limit" in out_sim.lower()
    assert not refused_out.exists()
    assert max(peak_sim, peak_gate, peak_fix) < 20_000_000


def test_cli_rejects_oversized_plain_gcode_and_gzip_under_cap(tmp_path, monkeypatch, capsys):
    import gzip

    monkeypatch.setitem(parser.load_gcode_or_3mf.__kwdefaults__, "max_uncompressed_bytes", 50_000)
    plain = tmp_path / "oversized.gcode"
    plain.write_text(BOMB_PAYLOAD[:65_000], encoding="utf-8")
    gz_path = tmp_path / "oversized.gcode.gz"
    with gzip.open(gz_path, "wb") as gz_out:
        gz_out.write(BOMB_PAYLOAD.encode("utf-8"))
    refused_out = tmp_path / "never_written_fixed.gcode"

    rc_plain, out_plain, peak_plain = _run_cli_bounded(["sim", str(plain), "--json"], capsys)
    rc_gz, out_gz, peak_gz = _run_cli_bounded(["sim", str(gz_path), "--json"], capsys)
    rc_fix, out_fix, peak_fix = _run_cli_bounded(
        ["fix", str(plain), "-o", str(refused_out), "--json"], capsys
    )

    assert rc_plain == 2 and "limit" in out_plain.lower()
    assert rc_gz == 2 and "limit" in out_gz.lower()
    assert rc_fix == 2 and json.loads(out_fix)["ok"] is False
    assert not refused_out.exists()
    assert max(peak_plain, peak_gz, peak_fix) < 20_000_000


@pytest.mark.parametrize(
    "bad_member",
    [
        "../evil.gcode",
        "subdir/../../escape.txt",
        "/etc/passwd",
        r"C:\Windows\win.ini",
    ],
)
def test_cli_refuses_path_traversal_3mf_across_commands(tmp_path, bad_member, capsys):
    work = tmp_path / "work"
    work.mkdir()
    clean = _plate_archive(work / "clean.3mf")
    hostile = _plate_archive(work / "hostile.3mf", extra=[(bad_member, "pwned\n")])
    refused_out = work / "refused_fixed.3mf"
    before_tree = _tree(tmp_path)

    rc_sim, out_sim, _ = _run_cli_bounded(["sim", str(hostile), "--json"], capsys)
    rc_gate, out_gate, _ = _run_cli_bounded(["gate", str(hostile), "--json"], capsys)
    rc_diff, out_diff, _ = _run_cli_bounded(
        ["diff", str(clean), str(hostile), "--json"], capsys
    )
    rc_batch, out_batch, _ = _run_cli_bounded(
        ["batch", str(hostile), "--json", "--fail-on-error"], capsys
    )
    rc_fix, out_fix, _ = _run_cli_bounded(
        ["fix", str(hostile), "-o", str(refused_out), "--json"], capsys
    )

    assert rc_sim == 2 and json.loads(out_sim)["ok"] is False
    assert rc_gate == 2 and json.loads(out_gate)["decision"] == "BLOCK"
    assert rc_diff == 2 and json.loads(out_diff)["ok"] is False
    batch_payload = json.loads(out_batch)
    assert rc_batch == 3 and batch_payload["summary"]["errors"] == 1
    assert rc_fix == 2 and json.loads(out_fix)["ok"] is False
    assert not refused_out.exists()
    assert _tree(tmp_path) == before_tree


def test_cli_fix_refuses_directory_and_null_byte_output_targets(tmp_path, capsys):
    source = tmp_path / "part.gcode"
    source.write_text(BENIGN_GCODE, encoding="utf-8")
    existing_dir = tmp_path / "out_dir"
    existing_dir.mkdir()

    rc_dir, out_dir, _ = _run_cli_bounded(
        ["fix", str(source), "-o", str(existing_dir), "--json"], capsys
    )
    rc_nul, out_nul, _ = _run_cli_bounded(
        ["fix", str(source), "-o", str(tmp_path / "bad\x00name.gcode"), "--json"], capsys
    )

    assert rc_dir == 2 and json.loads(out_dir)["ok"] is False
    assert rc_nul == 2 and json.loads(out_nul)["ok"] is False


def test_simulate_respects_custom_max_uncompressed_bytes(tmp_path):
    extra_pad = "\n".join(
        f"G1 X{100.0 + (i % 10):.1f} Y{100.0 + (i % 10):.1f} E{0.5 + i * 0.01:.3f}"
        for i in range(150)
    )
    large_gcode = BENIGN_GCODE + "\n" + extra_pad + "\n"
    archive = _plate_archive(tmp_path / "medium_plate.3mf", gcode=large_gcode)

    with pytest.raises(ValueError, match="limit"):
        simulator.simulate(archive, profile="bambu_p2s", max_uncompressed_bytes=2_000)

    ok_sim = simulator.simulate(
        archive, profile="bambu_p2s", max_uncompressed_bytes=200_000
    )
    assert ok_sim.ok is True
