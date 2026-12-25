"""Regression tests for the AlexCodingAgent fork of PrintGuard.

Each test pins one defect found by testing the upstream 0.1.0 tree against
real OrcaSlicer output for a FlashForge Creator 5 Pro and synthetic jobs:

* Orca's BEFORE_/AFTER_LAYER_CHANGE markers were counted as layers too, so a
  120-layer print reported 362 layers.
* The collision check tested the obstacle from the move's END POINT only, so
  a long travel crossing a tall feature and ending clear of it was missed.
* Pure Z moves were skipped entirely, so a G1 Z descent into the part printed
  nothing (and an absolute park move was only caught if an XY move followed).
* A slice-tagged bridge was flagged as a floating extrusion.
* The flow limit was chosen from materials[0] for every tool.
* Bambu-specific prime-tower and AMS purge rules were applied to a machine
  with independent toolheads.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pytest

from printguard.parser import load_gcode_or_3mf
from printguard.profiles import get_profile, list_profiles
from printguard.simulator import simulate

FILAMENT_AREA = math.pi * (1.75 / 2.0) ** 2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _hdr(materials: str = "PLA", extra: str = "") -> list[str]:
    return [
        "; fork regression fixture",
        f"; filament_type = {materials}",
        "; filament_colour = #000000",
        "; layer_height = 0.2",
        "M82",
        "G90",
        "M83",
        "G1 Z0.2 F600",
        "G1 X40 Y40 F6000",
    ] + ([extra] if extra else [])


def _square(x0: float, y0: float, size: float, z: float, *, start: bool = True) -> list[str]:
    pts = [
        (x0, y0),
        (x0 + size, y0),
        (x0 + size, y0 + size),
        (x0, y0 + size),
        (x0, y0),
    ]
    out = ["G1 Z%.3f F600" % z]
    if start:
        out.append("G1 X%.3f Y%.3f F6000" % pts[0])
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        d = math.hypot(bx - ax, by - ay)
        out.append("G1 X%.3f Y%.3f E%.5f F1200" % (bx, by, d * 0.2 * 0.45 / 2.405))
    out.append("G1 E-0.8 F2400")
    return out


def _orca_layer(z: float, lines: list[str]) -> list[str]:
    return [";LAYER_CHANGE", ";Z:%.3f" % z, *lines]


def _codes(result, severity: str = "FAIL") -> list[str]:
    return [f.code for f in result.findings if f.severity == severity]


def _find(result, code: str):
    return [f for f in result.findings if f.code == code]


def _write_3mf(path: Path, gcode: str, settings: dict) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", gcode.encode("utf-8"))
        zf.writestr(
            "Metadata/project_settings.config", json.dumps(settings).encode("utf-8")
        )
    return path


# ---------------------------------------------------------------------------
# 1. layer markers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("markers", ["orca", "bambu"])
def test_layer_count_ignores_before_and_after_layer_change(markers):
    lines = _hdr()
    for index in range(5):
        z = round(0.2 * (index + 1), 3)
        if markers == "orca":
            lines += [
                ";LAYER_CHANGE",
                ";Z:%.3f" % z,
                ";BEFORE_LAYER_CHANGE",
                ";AFTER_LAYER_CHANGE",
            ]
        else:
            lines += ["; CHANGE_LAYER", ";Z:%.3f" % z]
        lines += _square(80, 80, 20, z, start=(index == 0))
    result = simulate("\n".join(lines) + "\n", profile="generic_corexy_256")
    assert result.layer_count == 5


# ---------------------------------------------------------------------------
# 2. swept collision
# ---------------------------------------------------------------------------


def _tower(top_layers: int = 30, x0: float = 100, y0: float = 100, size: float = 20):
    lines = _hdr()
    for index in range(top_layers):
        z = round(0.2 * (index + 1), 3)
        lines += _orca_layer(z, _square(x0, y0, size, z, start=True))
    return lines


def test_long_travel_crossing_a_tower_is_flagged_even_with_clear_endpoint():
    lines = _tower()
    # Leave at the top, drop in clear air, then sweep across the 6 mm tower
    # and stop far past it.
    lines += [
        "G1 X200 Y130 F6000",
        "G1 Z1.0 F600",
        "G1 X20 Y130 F6000",
    ]
    result = simulate("\n".join(lines) + "\n", profile="generic_corexy_256")
    hits = _find(result, "COLLISION_TOOLHEAD")
    assert hits, sorted(set(_codes(result)))
    assert hits[0].severity == "FAIL"


def test_travel_that_stops_clear_of_the_tower_stays_a_warning_only():
    lines = _tower()
    lines += ["G1 X200 Y130 F6000", "G1 Z1.0 F600", "G1 X175 Y130 F6000"]
    result = simulate("\n".join(lines) + "\n", profile="generic_corexy_256")
    assert not _find(result, "COLLISION_TOOLHEAD")


# ---------------------------------------------------------------------------
# 3. Z descents
# ---------------------------------------------------------------------------


def test_z_only_descent_into_printed_material_is_a_fail():
    lines = _tower(top_layers=20, x0=80, y0=80)
    lines += ["G1 Z1.0 F600"]
    result = simulate("\n".join(lines) + "\n", profile="generic_corexy_256")
    hits = _find(result, "COLLISION_TOOLHEAD")
    assert hits, sorted(set(_codes(result)))
    hit = hits[0]
    assert hit.severity == "FAIL"
    assert hit.metrics["descent_mm"] == pytest.approx(3.0, abs=0.01)
    assert "Vertical descent" in hit.message


def test_z_hop_above_printed_material_is_inert():
    lines = _tower(top_layers=20, x0=80, y0=80)
    lines += ["G1 Z8.0 F600", "G1 Z4.2 F600", "G1 Z4.6 F600"]
    result = simulate("\n".join(lines) + "\n", profile="generic_corexy_256")
    assert not _find(result, "COLLISION_TOOLHEAD")


# ---------------------------------------------------------------------------
# 4. bridge feature
# ---------------------------------------------------------------------------


def _pillars_and_bridge(gap: float, tag: bool) -> str:
    left_x = 80.0
    right_x = left_x + 10.0 + gap
    lines = _hdr()
    for index in range(30):  # 6.0 mm pillars
        z = round(0.2 * (index + 1), 3)
        lines += _orca_layer(z, _square(left_x, 80, 10, z, start=True))
        lines += _square(right_x, 80, 10, z, start=True)
    lines += [";LAYER_CHANGE", ";Z:6.200", "G1 Z6.200 F600"]
    lines += ["G1 X%.3f Y85 F6000" % (left_x + 10.0)]
    if tag:
        lines.append(";TYPE:Bridge")
    lines += [
        "G1 X%.3f Y85 E%.5f F1200" % (right_x, gap * 0.2 * 0.45 / 2.405),
        "G1 E-0.8 F2400",
    ]
    return "\n".join(lines) + "\n"


def test_untagged_bridge_span_still_fails():
    result = simulate(_pillars_and_bridge(20.0, tag=False), profile="generic_corexy_256")
    hits = _find(result, "FLOATING_EXTRUSION")
    assert hits
    assert "feature" in hits[0].metrics


def test_tagged_bridge_span_up_to_the_limit_passes():
    result = simulate(
        _pillars_and_bridge(18.0, tag=True), profile="generic_corexy_256"
    )
    assert not _find(result, "FLOATING_EXTRUSION")


def test_tagged_bridge_span_over_the_limit_still_fails():
    result = simulate(
        _pillars_and_bridge(30.0, tag=True), profile="generic_corexy_256"
    )
    assert _find(result, "FLOATING_EXTRUSION")


# ---------------------------------------------------------------------------
# 5. per-tool material flow limit
# ---------------------------------------------------------------------------


def _two_tool_flow_gcode(second_e: float) -> str:
    # PETG first (tool 0), PLA on T2 (material index 2).  PLA's limit is 21
    # mm3/s on bambu_p2s; PETG's is 12.  Tool 2 gets a relative E of
    # ``second_e`` over a 20 mm move at F1200 (20 mm/s), i.e. a nominal flow
    # of 2.405 * second_e mm3/s.
    return "\n".join(
        [
            "; fork flow fixture",
            "; filament_type = PETG;PETG;PLA;PLA",
            "; filament_colour = #1B1B1B;#FFF245;#1B1B1B;#FFF245",
            "M82",
            "G90",
            "M83",
            "G1 Z0.2 F600",
            "T0",
            "G1 X40 Y40 F6000",
            "G1 X60 Y40 E1.5 F1200",
            "T2",
            "G1 X60 Y60 F6000",
            "G1 X80 Y60 E%.3f F1200" % second_e,
        ]
    ) + "\n"


def test_flow_limit_uses_the_active_tool_material_not_materials_zero():
    # ~14.4 mm3/s: above the PETG limit (12) but below the PLA limit (21).
    middle = simulate(_two_tool_flow_gcode(6.0), profile="bambu_p2s")
    assert not _find(middle, "OVER_VOLUMETRIC_FLOW")

    # ~24 mm3/s: above PLA's 21 limit; the finding must name PLA and 21.
    high = simulate(_two_tool_flow_gcode(10.0), profile="bambu_p2s")
    hits = _find(high, "OVER_VOLUMETRIC_FLOW")
    assert hits
    assert hits[0].metrics["material"] == "PLA"
    assert hits[0].metrics["limit_mm3_s"] == 21.0


# ---------------------------------------------------------------------------
# 6. FlashForge C5P profile
# ---------------------------------------------------------------------------


def test_flashforge_c5p_profile_is_registered_with_its_machine_facts():
    assert "flashforge_c5p" in list_profiles()
    profile = get_profile("c5p")
    assert profile.id == "flashforge_c5p"
    assert (profile.bed_x_mm, profile.bed_y_mm, profile.bed_z_mm) == (256.0, 256.0, 256.0)
    assert profile.max_flow_pla_mm3_s == 12.0
    assert profile.max_flow_petg_mm3_s == 18.0
    assert profile.independent_toolheads is True
    assert profile.requires_prime_tower is False
    data = profile.to_dict()
    assert data["independent_toolheads"] is True
    assert data["requires_prime_tower"] is False


def _multicolour_3mf(tmp_path: Path) -> Path:
    lines = _hdr("PETG;PLA")
    lines += ["T0", "G1 X60 Y40 E1.5 F1200", "T1", "G1 X60 Y60 E1.5 F1200"]
    return _write_3mf(
        tmp_path / "two_tool.3mf",
        "\n".join(lines) + "\n",
        {
            "print_settings_id": "Fork test",
            "enable_prime_tower": "1",
            "wipe_tower_x": ["200"],
            "wipe_tower_y": ["200"],
            "different_settings_to_system": ["", "", ""],
            "filament_colour": ["#1B1B1B", "#FFF245"],
        },
    )


def test_c5p_profile_suppresses_bambu_tower_and_ams_purge_noise(tmp_path):
    path = _multicolour_3mf(tmp_path)

    bambu = simulate(path, profile="bambu_p2s")
    assert _find(bambu, "SLICER_PROJECT_SETTINGS_DRIFT")
    assert _find(bambu, "LOW_FLUSH_POLYMER_MIX")

    c5p = simulate(path, profile="flashforge_c5p")
    assert not _find(c5p, "SLICER_PROJECT_SETTINGS_DRIFT")
    assert not _find(c5p, "LOW_FLUSH_POLYMER_MIX")


def test_c5p_profile_still_flags_real_bounds_and_collision():
    lines = _tower()
    lines += ["G1 X200 Y130 F6000", "G1 Z1.0 F600", "G1 X20 Y130 F6000"]
    lines += ["G1 X260 Y130 E0.5 F1200"]  # extruding outside the 256 mm bed
    result = simulate("\n".join(lines) + "\n", profile="flashforge_c5p")
    assert _find(result, "COLLISION_TOOLHEAD")
    assert _find(result, "OUT_OF_BOUNDS")
