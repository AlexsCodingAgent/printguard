"""Comprehensive 3D WebGL + Canvas3D inspector, security, edge-case, and Colab tests."""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from printguard import profiles, simulator, viewer3d, visualize
from printguard.demo import build_demo_gcode

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "colab" / "PrintGuard_Quickstart.ipynb"
README_PATH = REPO_ROOT / "README.md"
EXPECTED_COLAB_BADGE = (
    "https://colab.research.google.com/github/cjchanh/printguard/"
    "blob/main/colab/PrintGuard_Quickstart.ipynb"
)

XSS_PAYLOAD = "</script><script>alert('xss')</script><img src=x onerror=alert(1)>"
REQUIRED_CONTROLS = (
    "3D Orbit",
    "Follow Nozzy",
    "Nozzle Cam",
    "Gantry Side",
    "2D Top",
    "GO CRAZY",
    "Jump to Next Crash",
    "Replay Crash",
    "SFX",
    "gl3d",
    "tower",
    "bed",
)
FORBIDDEN_JS_SINKS = (
    "innerHTML",
    "outerHTML",
    "insertAdjacentHTML",
    "new Function",
    "document.write",
)


def _node_binary() -> str:
    """Resolve Node.js from PATH or ~/.local/bin/node, skipping only if absent."""

    on_path = shutil.which("node")
    if on_path:
        return on_path
    fallback = Path.home() / ".local" / "bin" / "node"
    if fallback.is_file():
        return str(fallback)
    pytest.skip("node binary not found on PATH or ~/.local/bin/node")


def _reject_non_finite(token: str) -> None:
    raise AssertionError(f"Non-finite JSON constant in pg-data: {token!r}")


def _extract_pg_data_raw(html_text: str) -> str:
    match = re.search(
        r'<script id="pg-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None, "Missing <script id='pg-data' type='application/json'>"
    return match.group(1)


def _parse_pg_data(html_text: str) -> dict:
    raw = _extract_pg_data_raw(html_text)
    assert "<" not in raw, "Literal '<' leaked into pg-data JSON"
    assert ">" not in raw, "Literal '>' leaked into pg-data JSON"
    assert "&" not in raw, "Literal '&' leaked into pg-data JSON"
    assert "\u2028" not in raw and "\u2029" not in raw, "Unescaped line/para separator"
    return json.loads(raw, parse_constant=_reject_non_finite)


def _extract_inline_js_blocks(html_text: str) -> list[str]:
    blocks = re.findall(
        r"<script(?![^>]*\btype=[\"']application/json[\"'])[^>]*>(.*?)</script>",
        html_text,
        re.DOTALL | re.IGNORECASE,
    )
    assert len(blocks) == 1, f"Expected exactly 1 inline JS block, got {len(blocks)}"
    return blocks


def _assert_offline_and_safe_dom(html_text: str) -> None:
    lowered = html_text.lower()
    assert "http://" not in lowered, "External http:// reference found in HTML/JS"
    assert "https://" not in lowered, "External https:// reference found in HTML/JS"
    for sink in FORBIDDEN_JS_SINKS:
        assert sink not in html_text, f"Forbidden DOM/JS sink {sink!r} found"
    assert not re.search(r"\beval\s*\(", html_text), "Forbidden eval() call found"
    assert "<canvas" in lowered
    assert "<script" in lowered


def _assert_controls_present(html_text: str) -> None:
    for marker in REQUIRED_CONTROLS:
        assert marker in html_text, f"Missing required UI/canvas marker: {marker!r}"


def _assert_node_syntax_ok(html_text: str, js_path: Path) -> None:
    node_bin = _node_binary()
    blocks = _extract_inline_js_blocks(html_text)
    js_path.write_text(blocks[0], encoding="utf-8")
    proc = subprocess.run(
        [node_bin, "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}\n{proc.stdout}"


def _assert_all_numbers_finite(obj, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")


def _clean_sim():
    return simulator.simulate(build_demo_gcode("clean_cube"), profile="bambu_p2s")


def _crash_sim():
    return simulator.simulate(build_demo_gcode("gantry_crash"), profile="bambu_p2s")


# ---------------------------------------------------------------------------
# 1. Node.js syntax check & offline / sink invariants across modes & scenarios
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["3d", "2d"])
@pytest.mark.parametrize("scenario", ["clean_cube", "gantry_crash", "floating_arch"])
def test_rendered_html_js_syntax_offline_and_controls(tmp_path, mode, scenario):
    sim = simulator.simulate(build_demo_gcode(scenario), profile="bambu_p2s")
    out = tmp_path / f"{scenario}_{mode}.html"
    written = viewer3d.render_3d_html_inspector(sim, out, mode=mode)
    assert written == out and out.exists()

    html_text = out.read_text(encoding="utf-8")
    _assert_offline_and_safe_dom(html_text)
    _assert_controls_present(html_text)
    _assert_node_syntax_ok(html_text, tmp_path / f"{scenario}_{mode}.js")

    parsed = _parse_pg_data(html_text)
    assert parsed["meta"]["mode"] == mode
    _assert_all_numbers_finite(parsed)


def test_visualize_render_html_inspector_delegates_3d_and_2d(tmp_path):
    sim = _crash_sim()
    for mode in ("3d", "2d"):
        out = tmp_path / f"delegate_{mode}.html"
        visualize.render_html_inspector(sim, out, mode=mode)
        html_text = out.read_text(encoding="utf-8")
        _assert_offline_and_safe_dom(html_text)
        _assert_controls_present(html_text)
        _assert_node_syntax_ok(html_text, tmp_path / f"delegate_{mode}.js")
        parsed = _parse_pg_data(html_text)
        assert parsed["meta"]["mode"] == mode


# ---------------------------------------------------------------------------
# 2. Full XSS injection tests across all user-controlled slots
# ---------------------------------------------------------------------------


def _assert_xss_contained(
    html_text: str,
    *,
    baseline_scripts: int,
    expect_html_escaped: bool = True,
) -> dict:
    lowered = html_text.lower()
    assert XSS_PAYLOAD not in html_text, "Raw XSS payload leaked into HTML"
    assert "</script><script>" not in lowered
    assert "<script>alert" not in lowered
    assert "<img src=x onerror" not in lowered
    assert html_text.count("<script") == baseline_scripts, (
        f"<script count changed: {html_text.count('<script')} != {baseline_scripts}"
    )
    if expect_html_escaped:
        assert "&lt;script&gt;" in html_text, "HTML slot escaping missing &lt;script&gt;"
    raw_json = _extract_pg_data_raw(html_text)
    assert "\\u003cscript" in raw_json.lower(), "JSON payload missing \\u003cscript escape"
    return _parse_pg_data(html_text)


@pytest.mark.parametrize(
    "field",
    [
        "title",
        "source_name",
        "profile_id",
        "finding.code",
        "finding.message",
        "finding.suggestion",
    ],
)
def test_xss_injection_across_every_field(tmp_path, field):
    baseline_html = viewer3d.render_3d_html_inspector(
        _clean_sim(), tmp_path / "baseline.html"
    ).read_text(encoding="utf-8")
    baseline_scripts = baseline_html.count("<script")

    sim = _clean_sim()
    kwargs = {}
    if field == "title":
        kwargs["title"] = XSS_PAYLOAD
    elif field == "source_name":
        sim.source_name = XSS_PAYLOAD
        kwargs["source_name"] = XSS_PAYLOAD
    elif field == "profile_id":
        sim.profile_id = XSS_PAYLOAD
    else:
        finding_kwargs = {
            "code": "TOP_SKIN_RIPPLE",
            "severity": "WARN",
            "layer": 1,
            "x_mm": 12.0,
            "y_mm": 12.0,
            "z_mm": 0.4,
            "message": "safe message",
            "suggestion": "safe suggestion",
        }
        attr_name = field.split(".", 1)[1]
        finding_kwargs[attr_name] = XSS_PAYLOAD
        sim.findings.append(simulator.Finding(**finding_kwargs))

    out = tmp_path / f"xss_{field.replace('.', '_')}.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out, **kwargs).read_text(
        encoding="utf-8"
    )
    _assert_offline_and_safe_dom(html_text)
    _assert_node_syntax_ok(html_text, tmp_path / f"xss_{field.replace('.', '_')}.js")

    parsed = _assert_xss_contained(
        html_text,
        baseline_scripts=baseline_scripts,
        expect_html_escaped=(not field.startswith("finding.")),
    )

    if field == "title":
        assert parsed["meta"]["title"] == XSS_PAYLOAD
    elif field == "source_name":
        assert parsed["meta"]["source"] == XSS_PAYLOAD
    elif field == "profile_id":
        assert parsed["meta"]["profile"] == XSS_PAYLOAD
    else:
        attr_name = field.split(".", 1)[1]
        assert any(f[attr_name] == XSS_PAYLOAD for f in parsed["findings"])


def test_xss_unicode_line_separators_and_proto_keys_in_pg_data(tmp_path):
    sim = _clean_sim()
    sim.source_name = "evil\u2028\u2029&<>\"'</script>"
    sim.stats["check_counts"] = {
        "__proto__": 9,
        "constructor": 8,
        "prototype": 7,
        "OUT_OF_BOUNDS": 2,
    }
    html_text = viewer3d.render_3d_html_inspector(
        sim, tmp_path / "sep.html"
    ).read_text(encoding="utf-8")
    parsed = _parse_pg_data(html_text)
    assert parsed["meta"]["source"] == sim.source_name
    assert set(parsed["meta"]["checkCounts"]) == {"OUT_OF_BOUNDS"}
    _assert_node_syntax_ok(html_text, tmp_path / "sep.js")


# ---------------------------------------------------------------------------
# 3. Edge cases & toxic values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gcode,label",
    [
        ("M82\nG90\nG1 Z0.2 F600\nG1 X1e9 Y10 E1.0 F1200\n", "huge_pos_x"),
        ("M82\nG90\nG1 Z0.2 F600\nG1 X-99999 Y10 E1.0 F1200\n", "huge_neg_x"),
        ("M82\nG90\nG1 Z0.2 F600\nG1 X1e9 Y-99999 F0\n", "combined_toxic_f0"),
    ],
)
def test_toxic_coordinates_and_zero_feedrate(tmp_path, gcode, label):
    sim = simulator.simulate(gcode, profile="bambu_p2s")
    assert any(f.code == "OUT_OF_BOUNDS" for f in sim.findings)

    out = tmp_path / f"{label}.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out).read_text(encoding="utf-8")
    _assert_offline_and_safe_dom(html_text)
    _assert_controls_present(html_text)
    _assert_node_syntax_ok(html_text, tmp_path / f"{label}.js")

    assert "OUT OF BOUNDS!" in html_text
    assert "clipSegmentToVisBox" in html_text
    assert "clampVisPoint" in html_text

    parsed = _parse_pg_data(html_text)
    _assert_all_numbers_finite(parsed)
    assert any(f["code"] == "OUT_OF_BOUNDS" for f in parsed["findings"])


def test_zero_moves_simulation_renders_cleanly(tmp_path):
    sim = simulator.simulate("; empty gcode\nM82\nG90\n", profile="bambu_p2s")
    assert sim.move_count == 0
    assert any(f.code == "NO_MOVES" for f in sim.findings)

    out = tmp_path / "zero_moves.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out).read_text(encoding="utf-8")
    _assert_offline_and_safe_dom(html_text)
    _assert_controls_present(html_text)
    _assert_node_syntax_ok(html_text, tmp_path / "zero_moves.js")

    parsed = _parse_pg_data(html_text)
    assert parsed["meta"]["moves"] == 0
    assert len(parsed["frames"]) == 1
    _assert_all_numbers_finite(parsed)


def test_single_move_simulation_renders_cleanly(tmp_path):
    sim = simulator.simulate("M82\nG90\nG1 X64 Y64 F1200\n", profile="bambu_p2s")
    assert sim.move_count == 1

    out = tmp_path / "one_move.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out).read_text(encoding="utf-8")
    _assert_offline_and_safe_dom(html_text)
    _assert_controls_present(html_text)
    _assert_node_syntax_ok(html_text, tmp_path / "one_move.js")

    parsed = _parse_pg_data(html_text)
    assert parsed["meta"]["moves"] == 1
    assert len(parsed["frames"]) == 1
    assert parsed["frames"][0]["x1"] == 64.0
    assert parsed["frames"][0]["y1"] == 64.0
    _assert_all_numbers_finite(parsed)


def test_custom_profile_with_inf_zone_sanitized_to_finite_json(tmp_path, monkeypatch):
    custom_zones = (
        profiles.ToolheadZone("nozzle_tip_cone", 0.0, 2.4, 3.0, 3.0, 3.0, 3.0),
        profiles.ToolheadZone("silicone_sock", 2.4, 4.5, 8.5, 8.5, 11.5, 10.5),
        profiles.ToolheadZone("duct_shroud", 4.5, 25.0, 24.0, 24.0, 34.0, 43.0),
        profiles.ToolheadZone(
            "x_gantry", 25.0, float("inf"), float("inf"), 256.0, 16.0, float("inf")
        ),
    )
    custom_profile = profiles.PrinterProfile(
        id="custom_inf_test",
        name="Custom Inf Test",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=250.0,
        usable_y_mm=250.0,
        usable_z_mm=250.0,
        safety_margin_mm=0.5,
        max_flow_pla_mm3_s=22.0,
        max_flow_petg_mm3_s=14.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=9.0,
        vfa_band_hz=(40.0, 120.0),
        zones=custom_zones,
    )
    monkeypatch.setitem(profiles.PROFILES, custom_profile.id, custom_profile)

    sim = simulator.simulate(build_demo_gcode("clean_cube"), profile=custom_profile)
    out = tmp_path / "custom_inf.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out).read_text(encoding="utf-8")

    raw_json = _extract_pg_data_raw(html_text)
    assert "Infinity" not in raw_json
    assert "NaN" not in raw_json

    parsed = _parse_pg_data(html_text)
    assert len(parsed["zones"]) == 4
    _assert_all_numbers_finite(parsed)
    gantry = parsed["zones"][3]
    assert gantry["z_max_mm"] == 256.0
    assert gantry["dx_neg_mm"] == 999.0
    assert gantry["dy_pos_mm"] == 999.0
    _assert_node_syntax_ok(html_text, tmp_path / "custom_inf.js")


def test_ragged_heightmap_grid_in_viewer_and_png(tmp_path):
    sim = simulator.SimulationResult(
        ok=True,
        verdict="PASS",
        profile_id="bambu_p2s",
        source_name="ragged.gcode",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        heightmap_grid=[
            [0.2, 0.4, 0.6],
            [0.8],
            [],
            "not-a-row",  # type: ignore[list-item]
            [float("nan"), float("inf"), 1.2, 2.4, 3.6],
        ],
    )
    out_html = tmp_path / "ragged.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out_html).read_text(
        encoding="utf-8"
    )
    parsed = _parse_pg_data(html_text)
    _assert_all_numbers_finite(parsed)
    assert math.isfinite(parsed["gridMax"]) and parsed["gridMax"] >= 1.2
    _assert_node_syntax_ok(html_text, tmp_path / "ragged.js")

    out_png = tmp_path / "ragged.png"
    visualize.render_heatmap_png(sim, out_png)
    png_bytes = out_png.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png_bytes[16:24])
    assert w == 768 and h == 768

    # Ragged grid starting with an empty row must still probe subsequent rows.
    sim_empty_first = simulator.SimulationResult(
        ok=True,
        verdict="PASS",
        profile_id="bambu_p2s",
        source_name="ragged_empty_first.gcode",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        heightmap_grid=[
            [],
            [0.8],
            "not-a-row",  # type: ignore[list-item]
            [float("nan"), float("inf"), 1.2, 2.4, 3.6],
        ],
    )
    parsed2 = _parse_pg_data(
        viewer3d.render_3d_html_inspector(
            sim_empty_first, tmp_path / "ragged2.html"
        ).read_text(encoding="utf-8")
    )
    _assert_all_numbers_finite(parsed2)
    assert parsed2["gridMax"] == 3.6


# ---------------------------------------------------------------------------
# 4. Colab notebook end-to-end execution check & README badge invariant
# ---------------------------------------------------------------------------


def _strip_ipython_magics(source: str) -> tuple[str, bool]:
    lines = source.splitlines()
    first = next((line.strip() for line in lines if line.strip()), "")
    if first.startswith("%%"):
        return "", True
    cleaned = [
        "" if line.lstrip().startswith(("!", "%")) else line for line in lines
    ]
    return "\n".join(cleaned), False


def test_colab_notebook_ast_and_end_to_end_execution(tmp_path, monkeypatch):
    assert NOTEBOOK_PATH.exists(), f"Missing notebook at {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells") or []
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3

    # Step 1: AST-parse every Python code cell.
    for idx, cell in enumerate(code_cells):
        raw = cell.get("source", "")
        src = raw if isinstance(raw, str) else "".join(raw)
        cleaned, is_magic = _strip_ipython_magics(src)
        if not is_magic:
            ast.parse(cleaned, filename=f"PrintGuard_Quickstart.ipynb:cell_{idx}")

    # Step 2: Execute every non-install code cell inside tmp_path without network/pip.
    monkeypatch.chdir(tmp_path)
    executed = 0
    last_ns: dict = {}
    for cell in code_cells:
        raw = cell.get("source", "")
        src = raw if isinstance(raw, str) else "".join(raw)
        if "pip install" in src or cell.get("id") == "setup-install":
            continue
        cleaned, is_magic = _strip_ipython_magics(src)
        if is_magic:
            continue
        ns: dict = {}
        exec(compile(cleaned, f"colab_{cell.get('id', executed)}", "exec"), ns)
        executed += 1
        last_ns = ns

    assert executed >= 3
    cinema_dir = tmp_path / "printguard_crash_cinema"
    assert (cinema_dir / "heatmap.png").is_file()
    tracker = cinema_dir / "tracker.html"
    assert tracker.is_file()
    tracker_html = tracker.read_text(encoding="utf-8")
    _assert_offline_and_safe_dom(tracker_html)
    _assert_controls_present(tracker_html)
    _assert_node_syntax_ok(tracker_html, tmp_path / "colab_tracker.js")

    plan = last_ns.get("plan")
    assert plan is not None and plan.ok is True
    assert len(plan.plates) >= 1


def test_readme_keeps_single_exact_colab_badge_url():
    assert README_PATH.exists(), f"Missing README at {README_PATH}"
    text = README_PATH.read_text(encoding="utf-8")
    urls = re.findall(
        r"https://colab\.research\.google\.com/github/[^\s)\"'<>]+",
        text,
    )
    assert urls == [EXPECTED_COLAB_BADGE]


def test_hud_layout_invariants_prevent_flex_compression(tmp_path):
    sim = _crash_sim()
    out = tmp_path / "hud_layout.html"
    html_text = viewer3d.render_3d_html_inspector(sim, out).read_text(encoding="utf-8")
    hud_block = re.search(r"\.hud\s*\{([^}]*)\}", html_text)
    assert hud_block is not None
    assert "flex: 0 0 auto" in hud_block.group(1)
    main_block = re.search(r"\.pg-main\s*\{([^}]*)\}", html_text)
    assert main_block is not None
    assert "grid-template-rows: minmax(0, 1fr)" in main_block.group(1)
    assert "rectOverlapArea" in html_text
    _assert_node_syntax_ok(html_text, tmp_path / "hud_layout.js")
