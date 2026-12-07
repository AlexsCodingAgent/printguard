"""Vision label persistence: one label per layer a defect is visible.

The defect this file pins: ``simulate`` dedupes findings on ``(code, layer)``,
so a defect that starts at layer 2 is reported at layer 2 only.  Every later
frame therefore looks negative even though the defect is still on the plate.

The fix is a second structure.  ``SimulationResult.findings`` is unchanged;
``SimulationResult.active_at_layer`` and ``vision_label_manifest`` carry the
persistent ranges, and only the six camera-visible codes may emit a label.
"""

from __future__ import annotations

import importlib
import json
import math

import pytest


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - bare checkout only
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


simulator = _require("printguard.simulator")

PROFILE = "generic_corexy_256"
FILAMENT_AREA = 2.405
LAYER_HEIGHT = 0.2
WIDTH = 0.45


class Job:
    """Minimal absolute-mode G-code emitter with correct extrusion maths."""

    def __init__(self, feed=900.0):
        self.feed = float(feed)
        self.x = 0.0
        self.y = 0.0
        self.e = 0.0
        self.lines = [
            "; printguard vision-label fixture",
            "M104 S210",
            "M140 S60",
            "M82",
            "G90",
            "G28",
            "G92 E0",
        ]

    def text(self):
        return "\n".join(self.lines) + "\n"

    def z(self, value, feed=600):
        self.lines.append(f"G1 Z{value:.3f} F{feed}")

    def travel(self, x, y, feed=6000):
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
        self.x, self.y = float(x), float(y)

    def line(self, x, y, feed=None):
        feed = self.feed if feed is None else float(feed)
        distance = math.hypot(x - self.x, y - self.y)
        self.e += distance * WIDTH * LAYER_HEIGHT / FILAMENT_AREA
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} E{self.e:.5f} F{feed:.0f}")
        self.x, self.y = float(x), float(y)

    def pillar(self, cx, size=4.0):
        half = size / 2.0
        self.travel(cx - half, 100.0 - half)
        self.line(cx + half, 100.0 - half)
        self.line(cx + half, 100.0 + half)
        self.line(cx - half, 100.0 + half)
        self.line(cx - half, 100.0 - half)


def bridged_print(top_layer: int = 5) -> str:
    """Two pillars with one mid-air span at layer 2, then pillars to ``top_layer``.

    The span at layer 2 has no contact support under it for 20 mm, so
    ``FLOATING_EXTRUSION`` fires there.  The layers above keep printing the
    pillars, so the defect stays visible for the rest of the print while the
    finding list keeps exactly one entry.
    """

    job = Job()
    for index in range(top_layer + 1):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.pillar(100.0)
        job.pillar(140.0)
        if index == 2:
            job.travel(110.0, 100.0)
            job.line(130.0, 100.0)
    return job.text()


def simulate(text: str):
    return simulator.simulate(text, profile=PROFILE, grid_res_mm=1.0)


# --------------------------------------------------------------------------
# 1. the finding list keeps its old size; the label range spans the print
# --------------------------------------------------------------------------
def test_persistent_label_spans_layers_after_onset() -> None:
    result = simulate(bridged_print())

    floating = [f for f in result.findings if f.code == "FLOATING_EXTRUSION"]
    assert len(floating) == 1, "dedupe on (code, layer) must be unchanged"
    onset = floating[0].layer
    assert onset == 2

    ranges = result.active_at_layer["FLOATING_EXTRUSION"]
    assert ranges == [[2, 5]], ranges

    labels = simulator.vision_labels(result)
    floating_labels = [row for row in labels if row["code"] == "FLOATING_EXTRUSION"]
    assert [row["layer"] for row in floating_labels] == [2, 3, 4, 5]
    assert [row["persisted"] for row in floating_labels] == [False, True, True, True]
    assert all(row["origin_layer"] == 2 for row in floating_labels)


def test_findings_are_byte_identical_across_runs() -> None:
    first = simulate(bridged_print())
    second = simulate(bridged_print())

    assert [f.to_dict() for f in first.findings] == [
        f.to_dict() for f in second.findings
    ]
    assert first.verdict == second.verdict


def test_to_dict_is_unchanged_unless_vision_labels_are_requested() -> None:
    result = simulate(bridged_print())

    plain = result.to_dict()
    assert "vision_labels" not in plain
    assert plain["findings"] == [f.to_dict() for f in result.findings]

    opted_in = result.to_dict(include_vision_labels=True)
    manifest = opted_in["vision_labels"]
    assert manifest["schema"] == "printguard.vision_labels/v1"
    assert manifest["finding_count"] == len(result.findings)
    assert manifest["label_count"] > manifest["finding_count"]
    assert plain["findings"] == opted_in["findings"]


def test_manifest_counts_match_the_untouched_finding_list() -> None:
    result = simulate(bridged_print())
    manifest = simulator.vision_label_manifest(result)

    assert manifest["finding_count"] == len(result.findings)
    assert manifest["label_count"] == len(manifest["labels"])
    assert set(manifest["labels_by_layer"]) == {
        row["layer"] for row in manifest["labels"]
    }
    # Every emitted label is for an allowed code only.
    assert {row["code"] for row in manifest["labels"]} <= simulator.CAMERA_VISIBLE_CODES


# --------------------------------------------------------------------------
# 2. only six of nineteen codes may emit a vision label
# --------------------------------------------------------------------------
def test_allow_list_is_six_of_nineteen() -> None:
    # The allow-list is declared; the total count is read from the simulator so a
    # code added by another lane cannot silently become labelable.
    assert len(simulator.CAMERA_VISIBLE_CODES) == 6
    assert simulator.VISION_REFUSED_CODES == frozenset(simulator.CHECK_CODES) - (
        simulator.CAMERA_VISIBLE_CODES
    )
    assert len(simulator.VISION_REFUSED_CODES) == len(simulator.CHECK_CODES) - 6
    assert len(simulator.CHECK_CODES) >= 19


def test_refused_code_cannot_emit_a_vision_label() -> None:
    for code in ("VFA_RINGING_RISK", "SHORT_LAYER_COOL_TIME", "TOP_SKIN_RIPPLE"):
        with pytest.raises(simulator.VisionLabelRefused) as error:
            simulator.emit_vision_label(code, 3)
        assert code in str(error.value)

    # Not even a code that is not a finding at all may slip through.
    with pytest.raises(simulator.VisionLabelRefused):
        simulator.emit_vision_label("TOOL_SWAP", 0)


def test_manifest_declares_a_reason_for_every_refusal() -> None:
    result = simulate(bridged_print())
    manifest = simulator.vision_label_manifest(result)

    assert len(manifest["refused_codes"]) == len(simulator.VISION_REFUSED_CODES)
    for row in manifest["refused_codes"]:
        assert row["reason"], row
        assert row["code"] not in manifest["allowed_codes"]


def test_ineligible_findings_never_reach_the_label_structure() -> None:
    result = simulate(bridged_print())

    for code in result.active_at_layer:
        assert code in simulator.CAMERA_VISIBLE_CODES, code


# --------------------------------------------------------------------------
# 3. a code with no persistence policy degrades safely
# --------------------------------------------------------------------------
def test_plate_scoped_code_runs_to_the_last_layer() -> None:
    finding = simulator.Finding(
        code="OUT_OF_BOUNDS",
        severity="FAIL",
        layer=1,
        x_mm=None,
        y_mm=None,
        z_mm=None,
        message="",
        suggestion="",
    )
    ranges = simulator._active_at_layer_ranges([finding], {}, 7)
    assert ranges == {"OUT_OF_BOUNDS": [[1, 7]]}


def test_onset_only_code_emits_one_layer() -> None:
    finding = simulator.Finding(
        code="LOW_FLUSH_POLYMER_MIX",
        severity="FAIL",
        layer=4,
        x_mm=None,
        y_mm=None,
        z_mm=None,
        message="",
        suggestion="",
    )
    ranges = simulator._active_at_layer_ranges([finding], {}, 40)
    assert ranges == {"LOW_FLUSH_POLYMER_MIX": [[4, 4]]}


def test_unrelated_far_object_does_not_inherit_the_label() -> None:
    """A defect anchored at x=20 must not extend because x=220 is printed later."""

    finding = simulator.Finding(
        code="FLOATING_EXTRUSION",
        severity="FAIL",
        layer=2,
        x_mm=20.0,
        y_mm=20.0,
        z_mm=0.6,
        message="",
        suggestion="",
    )
    cells = {
        (int(20 / simulator._PERSIST_CELL_MM), int(20 / simulator._PERSIST_CELL_MM)): 3,
        (int(220 / simulator._PERSIST_CELL_MM), int(20 / simulator._PERSIST_CELL_MM)): 60,
    }
    ranges = simulator._active_at_layer_ranges([finding], cells, 60)
    assert ranges == {"FLOATING_EXTRUSION": [[2, 3]]}


def test_ranges_merge_instead_of_overlapping() -> None:
    findings = [
        simulator.Finding(
            code="FLOATING_EXTRUSION",
            severity="FAIL",
            layer=2,
            x_mm=None,
            y_mm=None,
            z_mm=None,
            message="",
            suggestion="",
        ),
        simulator.Finding(
            code="FLOATING_EXTRUSION",
            severity="FAIL",
            layer=3,
            x_mm=None,
            y_mm=None,
            z_mm=None,
            message="",
            suggestion="",
        ),
    ]
    ranges = simulator._active_at_layer_ranges(findings, {}, 6)
    assert ranges == {"FLOATING_EXTRUSION": [[2, 6]]}


# --------------------------------------------------------------------------
# 4. the structure survives a JSON round trip (receipts, corpus rows)
# --------------------------------------------------------------------------
def test_manifest_is_json_serialisable() -> None:
    result = simulate(bridged_print())
    manifest = simulator.vision_label_manifest(result)

    encoded = json.dumps(manifest, sort_keys=True)
    decoded = json.loads(encoded)
    assert decoded["label_count"] == manifest["label_count"]
