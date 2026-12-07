"""Regression tests for all 9 Daybreak Local security findings in PrintGuard."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import time
import zipfile
from pathlib import Path

import pytest

from printguard import cli, compare, fixer, packer, parser, simulator


def _clean_plate_gcode(z: float = 0.2) -> str:
    return (
        "M82\nG90\nG92 E0\n"
        f"G1 Z{z:.2f} F600\n"
        "G1 X100 Y100 F6000\n"
        "G1 X140 Y100 E2.0 F1200\n"
        "G1 X140 Y140 E4.0 F1200\n"
        "G1 X100 Y140 E6.0 F1200\n"
        "G1 X100 Y100 E8.0 F1200\n"
    )


def _bad_plate_gcode() -> str:
    return (
        "M82\nG90\nG92 E0\n"
        "G1 Z0.2 F600\n"
        "G1 X100 Y100 F6000\n"
        "G1 X400 Y400 E5.0 F1200\n"
    )


# ---- Finding [1]: sparse layer DoS cap in vision-label exporter ----

def test_f1_sparse_layer_numbers_stay_bounded_in_vision_labels() -> None:
    huge = ";LAYER:0\nG1 Z0.2 F600\nG1 X100 Y100 E1\n;LAYER:10000000\nG1 X110 Y100 E2\n"
    with pytest.raises(ValueError, match="layer index"):
        parser.parse_gcode(huge)

    sparse = (
        "M82\nG90\nG92 E0\n"
        ";LAYER:0\nG1 Z4.0 F600\nG1 X100 Y100 F6000\nG1 X140 Y100 E2.0 F1200\n"
        ";LAYER:50000\nG1 Z4.2 F600\nG1 X100 Y100 F6000\nG1 X140 Y100 E4.0 F1200\n"
    )
    res = simulator.simulate(sparse, profile="bambu_p2s")
    labels = simulator.vision_labels(res)
    assert len(labels) <= 4
    assert {row["layer"] for row in labels} <= {0, 50000}

    fake = simulator.SimulationResult(
        findings=[simulator.Finding("OUT_OF_BOUNDS", "FAIL", 0, 1.0, 1.0, 0.2, "", "")],
        active_at_layer={"OUT_OF_BOUNDS": [[0, 100_000]]},
    )
    with pytest.raises(ValueError, match="budget"):
        simulator.vision_labels(fake, max_labels=100)


# ---- Finding [2]: gate receipt TOCTOU digest bound to exact simulated bytes ----

def test_f2_gate_receipt_binds_to_single_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "job.gcode"
    clean_bytes = _clean_plate_gcode().encode("utf-8")
    bad_bytes = _bad_plate_gcode().encode("utf-8")
    target.write_bytes(clean_bytes)
    clean_sha = hashlib.sha256(clean_bytes).hexdigest()

    real_load = parser.load_gcode_or_3mf

    def mutating_load(src, **kwargs):
        target.write_bytes(bad_bytes)
        return real_load(src, **kwargs)

    monkeypatch.setattr(parser, "load_gcode_or_3mf", mutating_load)
    receipt = compare.admissibility_gate(target, profile="bambu_p2s")
    assert receipt["input_sha256"] == clean_sha
    assert receipt["decision"] == "PASS"
    assert receipt["exit_code"] == 0


# ---- Finding [3]: 3MF repair duplicate members & expansion cap ----

def test_f3_3mf_repair_rejects_duplicate_members_and_enforces_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dup = tmp_path / "dup.3mf"
    with zipfile.ZipFile(dup, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", _clean_plate_gcode())
        zf.writestr("Metadata/asset.bin", b"A" * 100)
        zf.writestr("Metadata/asset.bin", b"B" * 100)
    out = tmp_path / "out.3mf"
    with pytest.raises(ValueError, match="duplicate"):
        fixer._fix_3mf_file(dup, out)
    assert not out.exists()

    big = tmp_path / "big.3mf"
    with zipfile.ZipFile(big, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", _clean_plate_gcode())
        zf.writestr("Metadata/blob.bin", b"X" * 2048)
    monkeypatch.setattr(fixer, "_MAX_3MF_MEMBER_BYTES", 512)
    with pytest.raises(ValueError, match="repair limit"):
        fixer._fix_3mf_file(big, out)
    assert not out.exists()


# ---- Finding [4]: STL file/triangle bounds ----

def test_f4_stl_inspection_enforces_byte_and_triangle_limits(tmp_path: Path) -> None:
    bin_stl = tmp_path / "many.stl"
    tri = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
    bin_stl.write_bytes(b"\0" * 80 + struct.pack("<I", 20) + tri * 20)
    with pytest.raises(ValueError, match="triangle count"):
        packer.inspect_stl(bin_stl, max_triangles=5)

    with pytest.raises(ValueError, match="byte limit"):
        packer.inspect_stl(bin_stl, max_bytes=100)

    facet = (
        "facet normal 0 0 1\n  outer loop\n"
        "    vertex 0 0 0\n    vertex 10 0 0\n    vertex 0 10 0\n"
        "  endloop\nendfacet\n"
    )
    ascii_stl = tmp_path / "many_ascii.stl"
    ascii_stl.write_text("solid s\n" + facet * 10 + "endsolid s\n")
    with pytest.raises(ValueError, match="triangle count"):
        packer.inspect_stl(ascii_stl, max_triangles=4)
    part = packer.inspect_stl(ascii_stl, max_triangles=20)
    assert part.x_mm == pytest.approx(10.0)


# ---- Finding [5]: geometry sampling CPU/work cap ----

def test_f5_geometry_sampling_bounded_for_huge_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = ["M82", "G90", "G92 E0", "G1 Z4.0 F600"]
    e = 0.0
    for i in range(40):
        x = 900000.0 if i % 2 == 0 else -900000.0
        e += 10.0
        lines.append(f"G1 X{x:.1f} Y{x:.1f} E{e:.2f} F1200")
    t0 = time.perf_counter()
    res = simulator.simulate("\n".join(lines) + "\n", profile="bambu_p2s")
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"sampling took too long: {elapsed:.2f}s"
    assert res.verdict == "FAIL"
    assert any(f.code == "OUT_OF_BOUNDS" for f in res.findings)

    monkeypatch.setattr(simulator, "_MAX_JOB_GEOMETRY_SAMPLES", 50)
    res_cap = simulator.simulate(
        "M82\nG90\nG92 E0\nG1 Z4.0 F600\nG1 X10 Y10 F6000\nG1 X240 Y240 E20 F1200\n",
        profile="bambu_p2s",
    )
    assert res_cap.verdict == "FAIL"
    assert any(f.code == "GEOMETRY_BUDGET_EXCEEDED" for f in res_cap.findings)


# ---- Finding [6]: job annotations cannot suppress mandatory motion checks ----

def test_f6_annotations_cannot_suppress_bounds_or_collision() -> None:
    def _arm_job(comment: str) -> str:
        return (
            "M82\nG90\nG92 E0\n"
            "G1 Z0.2 F600\n"
            "G1 X10 Y10 F6000\n"
            "G1 X248 Y10 E5 F1200\n"
            "G1 X248 Y128 E10 F1200\n"
            f"{comment}\n"
            "G1 X268 Y128 E12 F1200\n"
        )

    base = simulator.simulate(_arm_job("; TYPE:Outer wall"), profile="bambu_p2s")
    assert any(f.code == "OUT_OF_BOUNDS" for f in base.findings)

    for spoof in ("; TYPE:Purge", "; FEATURE:Wipe", "; FEATURE:Prime tower", "; TYPE:Start", "; TYPE:End"):
        spoofed = simulator.simulate(_arm_job(spoof), profile="bambu_p2s")
        assert any(f.code == "OUT_OF_BOUNDS" for f in spoofed.findings), f"{spoof} suppressed OUT_OF_BOUNDS"

    after_end = (
        _clean_plate_gcode()
        + "; EXECUTABLE_BLOCK_END\n"
        + "G1 X900 Y900 F6000\n"
    )
    res_end = simulator.simulate(after_end, profile="bambu_p2s")
    assert any(f.code == "OUT_OF_BOUNDS" for f in res_end.findings)


# ---- Finding [7]: multi-plate 3MF gate verification ----

def test_f7_multiplate_3mf_gate_checks_all_plates_and_supports_plate_scope(tmp_path: Path) -> None:
    archive = tmp_path / "multi.3mf"
    clean = _clean_plate_gcode() + ("; padding\n" * 40)
    bad = _bad_plate_gcode()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", clean)
        zf.writestr("Metadata/plate_2.gcode", bad)

    archive_receipt = compare.admissibility_gate(archive, profile="bambu_p2s")
    assert archive_receipt["decision"] == "BLOCK"
    assert archive_receipt["exit_code"] == 3
    assert archive_receipt["scope"] == "archive"
    members = {p["member"] for p in archive_receipt["evaluated_plates"]}
    assert members == {"Metadata/plate_1.gcode", "Metadata/plate_2.gcode"}

    plate1_receipt = compare.admissibility_gate(
        archive, profile="bambu_p2s", plate="Metadata/plate_1.gcode"
    )
    assert plate1_receipt["decision"] == "PASS"
    assert plate1_receipt["scope"] == "plate"
    assert len(plate1_receipt["evaluated_plates"]) == 1
    assert plate1_receipt["evaluated_plates"][0]["member"] == "Metadata/plate_1.gcode"
    assert plate1_receipt["input_sha256"] == hashlib.sha256(clean.encode("utf-8")).hexdigest()


# ---- Finding [8]: HTML inspector omits local input directory names ----

def test_f8_cli_html_inspector_omits_local_parent_directories(tmp_path: Path, capsys) -> None:
    secret_dir = tmp_path / "alice_private_project_dir"
    secret_dir.mkdir()
    job = secret_dir / "bracket.gcode"
    job.write_text(_clean_plate_gcode(), encoding="utf-8")
    out_html = tmp_path / "report.html"

    rc = cli.main(["sim", str(job), "--html", str(out_html)])
    capsys.readouterr()
    assert rc == 0
    html = out_html.read_text(encoding="utf-8")
    assert "alice_private_project_dir" not in html
    assert "bracket.gcode" in html


# ---- Finding [9]: terminal control-char stripping ----

def test_f9_cli_strips_terminal_escape_sequences(tmp_path: Path, capsys) -> None:
    ansi_job = (
        "; filament_type = PLA;PETG\x1b[31mFAKE_PASS\x1b[0m\r\n"
        "M82\nG90\nG92 E0\n"
        "G1 Z0.2 F600\n"
        "G1 X100 Y100 F6000\n"
        "G1 X140 Y100 E2.0 F1200\n"
        "M620 S1A\nT1\n"
        "G1 X140 Y140 E4.0 F1200\n"
    )
    job_path = tmp_path / "ansi_test.gcode"
    job_path.write_text(ansi_job, encoding="utf-8")

    rc = cli.main(["sim", str(job_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "\x1b" not in captured.out
    assert "\x1b" not in captured.err
