"""Hardening, bounds, and 3D Cinema regression tests for viewer3d & visualize."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

from printguard import profiles, simulator, viewer3d, visualize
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
