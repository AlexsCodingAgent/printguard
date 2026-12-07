"""Hardening, bounds, and 3D Cinema regression tests for viewer3d & visualize."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from printguard import parser, profiles, simulator, viewer3d, visualize
from printguard.demo import build_demo_gcode


def _png_dims(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_frame_records_caps_trace_and_preserves_critical_frames():
    frames = [
        {
            "l": i // 50,
            "x0": 20.0,
            "y0": 20.0,
            "z0": 0.2,
            "x1": 30.0,
            "y1": 30.0,
            "z1": 0.2,
            "t": float(i),
            "tr": 0,
            "spd": 100.0,
            "flw": 5.0,
            "sev": "FAIL" if i in (100, 25000, 44990) else ("WARN" if i == 12345 else None),
            "code": "COLLISION_TOOLHEAD" if i in (100, 25000, 44990) else ("TIGHT_CLEARANCE" if i == 12345 else None),
        }
        for i in range(45_000)
    ]
    sim = simulator.SimulationResult(
        ok=False,
        verdict="FAIL",
        profile_id="bambu_p2s",
        source_name="huge_trace.gcode",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        animation_trace=frames,
    )
    payload = viewer3d.build_viewer_payload(sim)
    out = payload["frames"]
    assert len(out) <= viewer3d._MAX_FRAMES
    assert len(out) == viewer3d._MAX_FRAMES
    fail_times = {f["t"] for f in out if f["sev"] == "FAIL"}
    warn_times = {f["t"] for f in out if f["sev"] == "WARN"}
    assert {100.0, 25000.0, 44990.0} <= fail_times
    assert 12345.0 in warn_times
    assert out[0]["t"] == 0.0
    assert out[-1]["t"] == 44999.0


def test_bed_dimension_bounds_clamped_in_viewer_and_png(tmp_path):
    sim = simulator.SimulationResult(
        ok=True,
        verdict="PASS",
        profile_id="bambu_p2s",
        source_name="giant_neg_bed.gcode",
        bed_x_mm=1e9,
        bed_y_mm=-50.0,
        heightmap_grid=[[1.0, 2.0], [3.0, 4.0]],
    )
    payload = viewer3d.build_viewer_payload(sim)
    assert payload["bed"]["x"] == 2000.0
    assert 0.0 < payload["bed"]["y"] <= 2000.0
    assert 0.0 < payload["bed"]["z"] <= 2000.0

    heat = tmp_path / "heat.png"
    delta = tmp_path / "delta.png"
    visualize.render_heatmap_png(sim, heat)
    visualize.render_delta_png(sim, sim, delta)
    assert _png_dims(heat) == (768, 768)
    assert _png_dims(delta) == (768, 768)


def test_png_dimension_heightmap_and_risk_points_caps(tmp_path):
    huge_row = [1.5] * 10_000
    huge_grid = [huge_row] * 10_000
    huge_risks = [{"x": 100.0, "y": 100.0, "code": "INFO_ONLY", "severity": "INFO"} for _ in range(100_000)]
    sim = simulator.SimulationResult(
        ok=True,
        verdict="PASS",
        profile_id="bambu_p2s",
        source_name="giant_grid.gcode",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        heightmap_grid=huge_grid,
        risk_points=huge_risks,
    )
    out_png = tmp_path / "clamped.png"
    visualize.render_heatmap_png(sim, out_png, width=16_000, height=16)
    assert _png_dims(out_png) == (4096, 96)

    delta_png = tmp_path / "delta_clamped.png"
    visualize.render_delta_png(sim, sim, delta_png, width=16_000, height=16)
    assert _png_dims(delta_png) == (4096, 96)

    payload = viewer3d.build_viewer_payload(sim)
    assert len(payload["grid"]) <= viewer3d._GRID_LIMIT
    assert len(payload["grid"][0]) <= viewer3d._GRID_LIMIT


def test_zones_proto_keys_source_paths_and_nan_findings(tmp_path):
    many_zones = [
        profiles.ToolheadZone(f"zone_{i}", 0.0, profiles.INF, profiles.INF, 1e9, -5.0, 20.0)
        for i in range(40)
    ]
    sim = simulator.SimulationResult(
        ok=False,
        verdict="FAIL",
        profile_id="bambu_p2s",
        source_name="/home/alice/secret/benchy.gcode",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        stats={
            "bed_max_z_mm": 1e9,
            "check_counts": {
                "__proto__": 1,
                "constructor": 2,
                "prototype": 3,
                "COLLISION_GANTRY": 4,
            },
        },
        findings=[
            simulator.Finding("COLLISION_TOOLHEAD", "FAIL", 3, float("nan"), 10.0, 2.0, "nan x", ""),
            simulator.Finding("COLLISION_GANTRY", "FAIL", 4, 10.0, float("inf"), 2.0, "inf y", ""),
            simulator.Finding("LOW_FLUSH_POLYMER_MIX", "FAIL", 5, None, None, None, "no coords", ""),
        ],
    )
    sim.zones = many_zones  # type: ignore[attr-defined]

    payload = viewer3d.build_viewer_payload(sim)
    assert len(payload["zones"]) <= 16
    assert payload["zones"][0]["dx_neg_mm"] == 999.0
    assert payload["zones"][0]["dx_pos_mm"] == 2000.0
    assert payload["zones"][0]["dy_neg_mm"] == 0.0
    assert payload["meta"]["source"] == "benchy.gcode"
    assert payload["meta"]["maxZ"] <= 1000.0
    assert set(payload["meta"]["checkCounts"]) == {"COLLISION_GANTRY"}
    assert all(not f["hasCoords"] for f in payload["findings"])
    # Empty trace fallback uses bed center when finding has no finite coords.
    assert payload["frames"][0]["x1"] == 128.0
    assert payload["frames"][0]["y1"] == 128.0
    json.dumps(payload, allow_nan=False)

    # Synthetic tags like <text> stay intact, and Windows paths strip cleanly.
    sim_win = simulator.SimulationResult(source_name=r"C:\prints\model.gcode", bed_x_mm=256.0, bed_y_mm=256.0)
    assert viewer3d.build_viewer_payload(sim_win)["meta"]["source"] == "model.gcode"
    sim_tag = simulator.SimulationResult(source_name="<text>", bed_x_mm=256.0, bed_y_mm=256.0)
    assert viewer3d.build_viewer_payload(sim_tag)["meta"]["source"] == "<text>"

    html_out = tmp_path / "hardened.html"
    viewer3d.render_3d_html_inspector(sim, html_out)
    html_text = html_out.read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "/home/alice/secret" not in html_text
    assert "OUT OF BOUNDS!" in html_text
    assert "GO CRAZY" in html_text
    assert "Jump to Next Crash" in html_text
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "new Function"):
        assert sink not in html_text
    assert not re.search(r"\beval\s*\(", html_text)


def test_rendered_inline_js_passes_node_syntax_check(tmp_path):
    node_bin = shutil.which("node")
    if not node_bin:
        return
    sim = simulator.simulate(build_demo_gcode("gantry_crash"), profile="bambu_p2s")
    out_html = tmp_path / "cinema.html"
    viewer3d.render_3d_html_inspector(sim, out_html, mode="3d")
    text = out_html.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", text, re.DOTALL)
    assert len(scripts) == 1
    js_file = tmp_path / "cinema.js"
    js_file.write_text(scripts[0], encoding="utf-8")
    subprocess.check_call([node_bin, "--check", str(js_file)])


def test_colab_notebook_cells_render_escaped_iframe_and_execute(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    nb = json.loads((repo_root / "colab/PrintGuard_Quickstart.ipynb").read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    for cell_index in (2, 3, 4):
        src = "".join(nb["cells"][cell_index]["source"])
        ns: dict = {}
        exec(src, ns)
        if cell_index in (2, 3):
            iframe = ns["iframe_html"]
            assert '<iframe srcdoc="' in iframe
            assert 'height="740"' in iframe
            assert "&lt;script" in iframe


def test_inf_zone_coordinates_serialize_with_allow_nan_false():
    sim = simulator.simulate(build_demo_gcode("clean_cube"), profile="bambu_p2s")
    payload = viewer3d.build_viewer_payload(sim)
    for zone in payload["zones"]:
        for key in ("z_min_mm", "z_max_mm", "dx_neg_mm", "dx_pos_mm", "dy_neg_mm", "dy_pos_mm"):
            assert math.isfinite(zone[key])
    json.dumps(payload, allow_nan=False)


# ---------------------------------------------------------------------------
# s1: headless Canvas3D fallback, malformed layer input, non-finite rejection
# ---------------------------------------------------------------------------

_CHROME_BINARY = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
_PLAYWRIGHT_PYTHON = Path("/opt/homebrew/opt/python@3.14/bin/python3.14")

# Graceful no-WebGL fallback hooks that must survive inside the rendered page.
_CANVAS3D_HOOKS = (
    "getContext('webgl'",
    "getContext('experimental-webgl'",
    "webglcontextlost",
    "webglcontextrestored",
    "renderCanvas3D",
    "NEAR_W = 0.05",
    "rendererBadge.textContent = 'Canvas3D'",
    "setRendererMode('canvas3d')",
)

_PLAYWRIGHT_DRIVER = r'''
import json
import sys

from playwright.sync_api import sync_playwright

html_path, chrome_path = sys.argv[1], sys.argv[2]

_NONBLANK_JS = """
() => {
  const bed = document.getElementById('bed');
  if (!bed || !bed.width || !bed.height) return false;
  const data = bed.getContext('2d').getImageData(0, 0, bed.width, bed.height).data;
  let painted = 0;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] > 0) {
      painted += 1;
      if (painted > 5000) return true;
    }
  }
  return false;
}
"""

page_errors = []
console_errors = []

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path=chrome_path,
        headless=True,
        args=[
            "--disable-webgl",
            "--disable-webgl2",
            "--disable-gpu",
            "--disable-software-rasterizer",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-extensions",
            "--hide-scrollbars",
            "--mute-audio",
        ],
    )
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    page.goto("file://" + html_path, wait_until="load")
    page.wait_for_function(
        "() => { var b = document.getElementById('rendererBadge');"
        " return !!b && b.textContent === 'Canvas3D'; }",
        timeout=20000,
    )
    page.wait_for_function(_NONBLANK_JS, timeout=20000)
    report = page.evaluate(
        """() => {
          const badge = document.getElementById('rendererBadge');
          const bed = document.getElementById('bed');
          const gl = document.getElementById('gl3d');
          const probe = document.createElement('canvas');
          const webgl = probe.getContext('webgl') || probe.getContext('experimental-webgl');
          const out = {
            badge: badge ? badge.textContent : null,
            badgeFallback: badge ? badge.classList.contains('fallback') : null,
            glDisplay: gl ? getComputedStyle(gl).display : null,
            bedWidth: bed ? bed.width : 0,
            bedHeight: bed ? bed.height : 0,
            nonBlankPixels: 0,
            distinctColors: 0,
            playBefore: document.getElementById('playBtn').textContent,
            webglAvailable: !!webgl,
          };
          if (bed && bed.width && bed.height) {
            const data = bed.getContext('2d').getImageData(0, 0, bed.width, bed.height).data;
            const seen = new Set();
            let painted = 0;
            for (let i = 0; i < data.length; i += 4) {
              if (data[i + 3] > 0) {
                painted += 1;
                seen.add(data[i] + ',' + data[i + 1] + ',' + data[i + 2] + ',' + data[i + 3]);
              }
            }
            out.nonBlankPixels = painted;
            out.distinctColors = seen.size;
          }
          return out;
        }"""
    )
    page.click("#playBtn")
    page.wait_for_timeout(150)
    report["playAfter"] = page.eval_on_selector("#playBtn", "el => el.textContent")
    page.click("#playBtn")
    page.wait_for_timeout(150)
    report["playBack"] = page.eval_on_selector("#playBtn", "el => el.textContent")
    browser.close()

report["pageErrors"] = page_errors
report["consoleErrors"] = console_errors
print(json.dumps(report))
'''


def _inline_scripts(html_text: str) -> list[str]:
    """Return every bare ``<script>`` body (the JSON data block is excluded)."""

    return re.findall(r"<script>(.*?)</script>", html_text, re.DOTALL)


def _reject_json_constant(token: str):
    raise AssertionError(f"non-finite JSON constant {token!r} leaked into the payload")


def _embedded_payload(html_text: str) -> dict:
    """Parse the embedded ``application/json`` block with NaN/Infinity rejected."""

    match = re.search(
        r'<script id="pg-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None, "embedded JSON payload block is missing"
    return json.loads(match.group(1), parse_constant=_reject_json_constant)


def _nonfinite_paths(value, path: str = "payload") -> list[str]:
    """Collect dotted paths of every non-finite float in a nested structure."""

    if isinstance(value, float):
        return [] if math.isfinite(value) else [path]
    if isinstance(value, dict):
        found = []
        for key, item in value.items():
            found.extend(_nonfinite_paths(item, f"{path}.{key}"))
        return found
    if isinstance(value, (list, tuple)):
        found = []
        for index, item in enumerate(value):
            found.extend(_nonfinite_paths(item, f"{path}[{index}]"))
        return found
    return []


def _playwright_python() -> Path | None:
    """Return a Playwright-capable interpreter, or ``None`` when unavailable."""

    python_bin = _PLAYWRIGHT_PYTHON
    if not python_bin.exists():
        return None
    probe = subprocess.run(
        [str(python_bin), "-c", "import playwright.sync_api"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return python_bin if probe.returncode == 0 else None


def test_headless_canvas3d_fallback_hooks_and_top_down_mode(tmp_path):
    sim = simulator.simulate(build_demo_gcode("gantry_crash"), profile="bambu_p2s")

    html_3d = viewer3d.render_3d_html_inspector(sim, tmp_path / "cinema_3d.html", mode="3d")
    text_3d = html_3d.read_text(encoding="utf-8")
    for hook in _CANVAS3D_HOOKS:
        assert hook in text_3d, f"missing no-WebGL Canvas3D fallback hook: {hook}"
    assert '"mode":"3d"' in text_3d
    assert "http://" not in text_3d and "https://" not in text_3d
    assert text_3d.count("<canvas") >= 3
    for canvas_id in ('id="gl3d"', 'id="bed"', 'id="tower"'):
        assert canvas_id in text_3d

    payload_2d = viewer3d.build_viewer_payload(sim, mode="2d")
    assert payload_2d["meta"]["mode"] == "2d"
    assert _nonfinite_paths(payload_2d) == []
    json.dumps(payload_2d, allow_nan=False)
    html_2d = viewer3d.render_3d_html_inspector(sim, tmp_path / "cinema_2d.html", mode="2d")
    text_2d = html_2d.read_text(encoding="utf-8")
    assert text_2d.count("<canvas") >= 3
    assert '"mode":"2d"' in text_2d
    for hook in _CANVAS3D_HOOKS:
        assert hook in text_2d
    assert _nonfinite_paths(_embedded_payload(text_2d)) == []

    node_bin = shutil.which("node")
    if node_bin:
        for index, page_text in enumerate((text_3d, text_2d)):
            scripts = _inline_scripts(page_text)
            assert len(scripts) == 1
            js_file = tmp_path / f"cinema_mode_{index}.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            check = subprocess.run(
                [node_bin, "--check", str(js_file)],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert check.returncode == 0, check.stderr


def test_chrome_without_webgl_renders_canvas3d_badge_and_plays_cleanly(tmp_path):
    sim = simulator.simulate(build_demo_gcode("gantry_crash"), profile="bambu_p2s")
    html_out = viewer3d.render_3d_html_inspector(sim, tmp_path / "no_webgl.html", mode="3d")
    html_text = html_out.read_text(encoding="utf-8")
    assert "getContext('webgl'" in html_text

    chrome_bin = _CHROME_BINARY
    if not chrome_bin.exists():
        pytest.skip("Chromium is not installed; headless no-WebGL probe skipped")
    python_bin = _playwright_python()
    if python_bin is None:
        pytest.skip("Playwright Python runtime is unavailable; headless no-WebGL probe skipped")

    driver = tmp_path / "playwright_probe.py"
    driver.write_text(_PLAYWRIGHT_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [str(python_bin), str(driver), str(html_out), str(chrome_bin)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        environment_markers = (
            "executable doesn't exist",
            "browser type.launch",
            "please install",
            "operation not permitted",
            "resource temporarily unavailable",
            "cannot open shared object",
            "no such file or directory",
            "permission denied",
        )
        if any(marker in combined for marker in environment_markers):
            pytest.skip(f"local Chromium/Playwright launch is unavailable: {combined[-400:]}")
        pytest.fail(f"Playwright probe failed: {combined[-2000:]}")

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, "Playwright probe produced no report"
    report = json.loads(lines[-1])

    assert report["webglAvailable"] is False, "--disable-webgl did not remove WebGL"
    assert report["badge"] == "Canvas3D"
    assert report["badgeFallback"] is True
    assert report["glDisplay"] == "none"
    assert report["bedWidth"] > 0 and report["bedHeight"] > 0
    assert report["nonBlankPixels"] > 5000
    assert report["distinctColors"] > 8
    assert report["playBefore"] == "Pause"
    assert report["playAfter"] == "Play"
    assert report["playBack"] == "Pause"
    assert report["pageErrors"] == []
    assert report["consoleErrors"] == []


_MALFORMED_LAYER_GCODE = """\
;LAYER:notanumber
G1 X10 Y10 Z0.2 E1 F1200
; LAYER_CHANGE
; Z:oops
G1 X20 Y10 Z0.2 E2
;LAYER:-5
G1 X20 Y20 Z-2 E1
;LAYER:3
G1 X10 Y20 E1
G1 X5 Y5 Z
G2 X15 Y15 I5 J0 E1
G1 Z-1 E1
G3 X20 Y20 R5

; just a comment

;LAYER:abc
G1 X40 Y30 Z E-1
M83
G1 X50 E1
G1 X60 E-2
"""


def test_malformed_layer_markers_never_crash_parse_simulate_or_render(tmp_path):
    parsed = parser.parse_gcode(_MALFORMED_LAYER_GCODE, source_name="malformed_layers.gcode")
    assert isinstance(parsed.layer_count, int)
    assert math.isfinite(float(parsed.layer_count))
    assert parsed.layer_count >= 0
    assert len(parsed.moves) > 0

    sim_from_parsed = simulator.simulate(parsed, profile="bambu_p2s")
    sim_from_text = simulator.simulate(_MALFORMED_LAYER_GCODE, profile="bambu_p2s")
    for sim in (sim_from_parsed, sim_from_text):
        assert math.isfinite(float(sim.layer_count))
        assert sim.layer_count >= 0
        assert sim.verdict in ("PASS", "WARN", "FAIL")
        for frame in sim.animation_trace:
            for key in ("x0", "y0", "z0", "x1", "y1", "z1", "t", "spd", "flw"):
                assert math.isfinite(float(frame[key])), f"non-finite frame {key}"

        payload = viewer3d.build_viewer_payload(sim)
        assert payload["meta"]["layers"] >= 0
        assert math.isfinite(float(payload["meta"]["maxZ"]))
        assert _nonfinite_paths(payload) == []
        json.dumps(payload, allow_nan=False)

        html_out = viewer3d.render_3d_html_inspector(
            sim, tmp_path / f"malformed_{sim.move_count}.html"
        )
        html_text = html_out.read_text(encoding="utf-8")
        assert "<canvas" in html_text
        assert _nonfinite_paths(_embedded_payload(html_text)) == []

    json.dumps(
        viewer3d.build_viewer_payload(sim_from_text, mode="2d"),
        allow_nan=False,
    )


@pytest.mark.parametrize("axis", ("X", "Y", "Z", "E", "F"))
@pytest.mark.parametrize("value", ("NaN", "-nan", "Inf", "+inf", "-inf", "1e309"))
def test_parse_gcode_rejects_nonfinite_axis_values(axis, value):
    with pytest.raises(ValueError):
        parser.parse_gcode(f"G1 {axis}{value}\n")
    with pytest.raises(ValueError):
        parser.parse_gcode(f"G0 X1 {axis}{value}\n")


@pytest.mark.parametrize("value", ("NaN", "-nan", "Inf", "+inf", "-inf", "1e309"))
def test_parse_gcode_rejects_nonfinite_arc_parameters(value):
    with pytest.raises(ValueError):
        parser.parse_gcode(f"G2 X10 Y10 I{value} J0\n")
    with pytest.raises(ValueError):
        parser.parse_gcode(f"G3 X10 Y10 R{value}\n")


def test_nan_and_infinity_simulation_result_is_sanitized_for_strict_json(tmp_path):
    nan = float("nan")
    inf = float("inf")
    sim = simulator.SimulationResult(
        ok=False,
        verdict="FAIL",
        profile_id="bambu_p2s",
        source_name="nonfinite.gcode",
        elapsed_s=nan,
        layer_count=nan,
        move_count=inf,
        estimated_time_s=-inf,
        min_clearance_mm=inf,
        bed_x_mm=nan,
        bed_y_mm=inf,
        stats={"bed_max_z_mm": nan, "check_counts": {"COLLISION_TOOLHEAD": nan, "COLLISION_GANTRY": inf}},
        heightmap_grid=[[nan, inf, -inf, 1e308], [nan, nan], [inf, -inf, nan, 0.2]],
        animation_trace=[
            {
                "l": nan,
                "x0": nan,
                "y0": inf,
                "z0": -inf,
                "x1": 1e308,
                "y1": -1e308,
                "z1": nan,
                "t": inf,
                "tr": nan,
                "spd": nan,
                "flw": inf,
                "sev": "FAIL",
                "code": "COLLISION_TOOLHEAD",
            },
            {
                "l": 2,
                "x0": inf,
                "y0": -inf,
                "z0": 1e308,
                "x1": nan,
                "y1": nan,
                "z1": inf,
                "t": nan,
                "spd": -inf,
                "flw": nan,
            },
        ],
        findings=[
            simulator.Finding("COLLISION_TOOLHEAD", "FAIL", 1, nan, inf, -inf, "nonfinite", ""),
            {
                "code": "TIGHT_CLEARANCE",
                "severity": "WARN",
                "layer": nan,
                "x_mm": inf,
                "y_mm": -inf,
                "z_mm": nan,
                "message": "dict finding",
                "suggestion": "",
            },
        ],
    )
    # ``bed_z_mm`` and ``zones`` are honoured when present on the result.
    sim.bed_z_mm = -inf  # type: ignore[attr-defined]
    sim.zones = [  # type: ignore[attr-defined]
        {
            "name": "x_gantry",
            "z_min_mm": nan,
            "z_max_mm": inf,
            "dx_neg_mm": -inf,
            "dx_pos_mm": nan,
            "dy_neg_mm": inf,
            "dy_pos_mm": -inf,
        },
        profiles.ToolheadZone("y_gantry", -inf, nan, inf, 1e308, -1e308, nan),
    ]

    payload = viewer3d.build_viewer_payload(sim)
    assert _nonfinite_paths(payload) == []
    text = json.dumps(payload, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text

    assert 0.0 < payload["bed"]["x"] <= viewer3d._MAX_BED_MM
    assert 0.0 < payload["bed"]["y"] <= viewer3d._MAX_BED_MM
    assert 0.0 < payload["bed"]["z"] <= viewer3d._MAX_BED_MM
    assert len(payload["zones"]) == 2
    for zone in payload["zones"]:
        for key in ("z_min_mm", "z_max_mm", "dx_neg_mm", "dx_pos_mm", "dy_neg_mm", "dy_pos_mm"):
            assert math.isfinite(zone[key])
            assert 0.0 <= zone[key] <= viewer3d._MAX_BED_MM
    for frame in payload["frames"]:
        for key in ("x0", "y0", "z0", "x1", "y1", "z1", "t", "spd", "flw"):
            assert math.isfinite(frame[key])
    for finding in payload["findings"]:
        for key in ("x", "y", "z"):
            assert math.isfinite(finding[key])
        assert abs(finding["x"]) <= 1e6 and abs(finding["y"]) <= 1e6
    for row in payload["grid"]:
        for value in row:
            assert math.isfinite(value)
    assert math.isfinite(payload["gridMax"])

    html_out = viewer3d.render_3d_html_inspector(sim, tmp_path / "nonfinite.html", mode="3d")
    html_text = html_out.read_text(encoding="utf-8")
    assert "<canvas" in html_text
    assert "NaN" not in html_text and "Infinity" not in html_text
    embedded = _embedded_payload(html_text)
    assert embedded["bed"] == payload["bed"]
    assert _nonfinite_paths(embedded) == []
