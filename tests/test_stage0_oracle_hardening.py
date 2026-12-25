"""Stage 0 oracle hardening: the five defects that made Stage 0 pass on paper.

Each test pins one defect so a regression fails here instead of in a receipt:

1. None coordinates aborting an adapter that calls ``float(None)``
2. ``repr(SimulationResult)`` hashing, which folded ``elapsed_s`` into identity
3. A ``;TYPE:``-driven threshold that let chord segmentation hide a 40 mm span
4. A ``;TYPE:``-driven role that let a comment erase a top-surface finding
5. Fail-open behaviour at the gate (silent profile fallback, SKIPPED, two votes)
"""

from __future__ import annotations

import hashlib
import random

import pytest

from printguard import compare, simulator
from printguard.parser import parse_gcode
from printguard.simulator import (
    CHECK_CODES,
    GLOBAL_CODES,
    LAYER_SCOPED_CODES,
    coordinate_scope,
    coordinates_expected,
    simulate,
)

HEAD = ["G21", "G90", "M82"]


def _midair_span(
    chunks: int, length_mm: float = 40.0, gap_mm: float = 0.0
) -> str:
    """A ``length_mm`` unsupported span at Z=4 in ``chunks`` pieces.

    ``gap_mm`` inserts a non-extruding step between pieces, which is the
    critic's R1 repro: a 1 um gap must not split the physical span.
    """

    segment = length_mm / chunks
    lines = list(HEAD) + ["; TYPE:Outer wall", "G1 Z4.000 F600", "G1 X100 Y100 F6000"]
    e = 0.0
    x = 100.0
    for index in range(chunks):
        if gap_mm and index:
            x += gap_mm
            lines.append(f"G1 X{x:.4f} Y100.000 F6000")
        x += segment
        e += segment * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{x:.4f} Y100.000 E{e:.5f} F1200")
    return "\n".join(lines) + "\n"


def _fast_skin(label: str, feed: str = "F15000") -> str:
    """A 40 mm x 8 mm patch at Z=0.2, printed fast, tagged with ``label``."""

    lines = list(HEAD) + ["G1 Z0.2 F600", f"; TYPE:{label}"]
    e = 0.0
    for row in range(5):
        y = 100.0 + row * 2.0
        lines.append(f"G1 X100.000 Y{y:.3f} F6000")
        e += 40 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X140.000 Y{y:.3f} E{e:.5f} {feed}")
        e += 40 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X100.000 Y{y:.3f} E{e:.5f} {feed}")
    return "\n".join(lines) + "\n"


def _abs_slab(size: float) -> str:
    """One 0.2 mm layer of ABS, ``size`` mm square."""

    lines = list(HEAD) + ["; filament_type = ABS", "G1 Z0.2 F600", "G1 X20 Y20 F6000"]
    e = 0.0
    for x, y in ((20 + size, 20.0), (20 + size, 20 + size), (20.0, 20 + size), (20.0, 20.0)):
        e += size * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
    return "\n".join(lines) + "\n"


def _codes(result) -> list[tuple[str, str]]:
    return sorted((f.code, f.severity) for f in result.findings)


# ---------------------------------------------------------------------------
# Item 1 - explicit coordinate scopes
# ---------------------------------------------------------------------------


def test_coordinate_scopes_partition_every_check_code():
    scopes = {code: coordinate_scope(code) for code in CHECK_CODES}
    assert set(scopes.values()) <= {"point", "layer", "global"}
    assert GLOBAL_CODES <= set(CHECK_CODES)
    assert LAYER_SCOPED_CODES <= set(CHECK_CODES)
    assert not (GLOBAL_CODES & LAYER_SCOPED_CODES)
    for code, scope in scopes.items():
        assert coordinates_expected(code) is (scope == "point")


def test_no_moves_is_a_global_finding_with_no_location():
    result = simulate("\n".join(HEAD) + "\n")
    no_moves = [f for f in result.findings if f.code == "NO_MOVES"]
    assert no_moves, [f.code for f in result.findings]
    finding = no_moves[0]
    assert finding.x_mm is None and finding.y_mm is None and finding.z_mm is None
    assert finding.has_location is False
    assert "x_mm" in finding.to_dict()


def test_chamber_warp_risk_is_geometric_for_high_shrink_materials():
    """Round 2: the warning is conditional on part span, and carries a point."""

    small = simulate(_abs_slab(12.0))
    assert not [f for f in small.findings if f.code == "CHAMBER_WARP_RISK"]

    large = simulate(_abs_slab(152.0))
    warp = [f for f in large.findings if f.code == "CHAMBER_WARP_RISK"]
    assert warp, [f.code for f in large.findings]
    assert warp[0].has_location is True
    assert warp[0].metrics["span_limit_mm"] == 150.0
    assert warp[0].metrics["material"] == "ABS"


def test_point_codes_always_carry_three_finite_axes():
    for chords in (1, 10, 20):
        result = simulate(_midair_span(chords))
        for finding in result.findings:
            if coordinate_scope(finding.code) != "point":
                continue
            assert finding.x_mm is not None
            assert finding.y_mm is not None
            assert finding.z_mm is not None


# ---------------------------------------------------------------------------
# Item 2 - canonical identity
# ---------------------------------------------------------------------------


def test_canonical_digest_ignores_wall_clock_and_repeats():
    text = _midair_span(10)
    digests = [compare.admissibility_gate(simulate(text))["canonical_sha256"]
               for _ in range(3)]
    assert len(set(digests)) == 1, digests
    assert len(digests[0]) == 64


def test_canonical_digest_tracks_input_bytes_and_grid():
    text = _midair_span(10)
    base = compare.admissibility_gate(simulate(text))["canonical_sha256"]
    other = compare.admissibility_gate(simulate(_midair_span(20)))["canonical_sha256"]
    assert base != other

    coarse = compare.admissibility_gate(simulate(text, grid_res_mm=0.5))
    assert coarse["grid_res_mm"] == 0.5
    assert coarse["canonical_sha256"] != base


def test_receipt_reports_the_input_digest_not_a_result_digest():
    text = _midair_span(1)
    receipt = compare.admissibility_gate(simulate(text))
    assert receipt["input_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert receipt["input_sha256_status"] == "parsed_bytes"
    assert "elapsed" not in receipt


# ---------------------------------------------------------------------------
# Item 3 - continuous-span support analysis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resolution", [1.0, 0.5])
@pytest.mark.parametrize(
    ("chunks", "gap"),
    [(1, 0.0), (10, 0.0), (20, 0.0), (11, 0.001)],
)
def test_chord_segmentation_cannot_change_the_verdict(chunks, gap, resolution):
    """Colinear chords, offset chunks, and 1 um steps all give one verdict."""

    result = simulate(_midair_span(chunks, gap_mm=gap), grid_res_mm=resolution)
    floating = [f for f in result.findings if f.code == "FLOATING_EXTRUSION"]
    assert floating, [f.code for f in result.findings]
    assert result.verdict == "FAIL"
    assert floating[0].metrics["run_mm"] == pytest.approx(40.0, abs=0.6)
    assert floating[0].metrics["gap_mm"] == pytest.approx(4.0, abs=0.01)


def test_random_subdivision_cannot_change_the_verdict():
    """Cuts at random offsets with 1 um gaps, 20 seeded draws, same verdict."""

    base = 100.0
    length = 40.0
    for seed in range(20):
        rng = random.Random(seed)
        cuts = sorted(rng.uniform(0.2, length - 0.2) for _ in range(rng.randint(2, 12)))
        edges = [0.0, *cuts, length]
        rng.shuffle(edges[1:-1])
        lines = list(HEAD) + [
            "; TYPE:Outer wall",
            "G1 Z4.000 F600",
            f"G1 X{base:.4f} Y100.000 F6000",
        ]
        e = 0.0
        cursor = 0.0
        for edge in sorted(edges)[1:]:
            segment = edge - cursor
            if segment <= 0.0:
                continue
            x = base + edge
            e += segment * 0.42 * 0.2 / 2.405
            lines.append(f"G1 X{x:.4f} Y100.000 E{e:.5f} F1200")
            # 1 um non-extruding step before every following piece
            if edge < length:
                lines.append(f"G1 X{x + 0.001:.4f} Y100.000 F6000")
                cursor = edge + 0.001
            else:
                cursor = edge
        result = simulate("\n".join(lines) + "\n", grid_res_mm=1.0)
        floating = [f for f in result.findings if f.code == "FLOATING_EXTRUSION"]
        assert floating, f"seed {seed}: no finding; codes={sorted(c.code for c in result.findings)}"
        assert result.verdict == "FAIL", f"seed {seed}: {result.verdict}"
        assert floating[0].metrics["run_mm"] == pytest.approx(40.0, abs=1.0), seed


def test_float_runs_merge_across_sub_cell_gaps():
    """The unit of the fix: path runs continued by cell adjacency, not epsilon."""

    parsed = parse_gcode(_midair_span(11, gap_mm=0.001))
    grouped = simulator._group_by_layer(list(enumerate(parsed.moves)))
    hm = simulator._HeightMap(256.0, 256.0, 1.0)
    runs = simulator._layer_float_runs(grouped[0], hm, 1.0, 1, 6)
    assert len(runs) == 1, [round(run["length_mm"], 2) for run in runs]
    assert runs[0]["length_mm"] == pytest.approx(40.0, abs=0.6)
    assert runs[0]["bridged"] is False


def test_a_bridged_gap_is_not_a_free_span():
    """Material within the bridge radius under the whole run keeps it quiet."""

    lines = list(HEAD) + ["G1 Z0.2 F600", "G1 X100 Y100 F6000"]
    e = 0.0
    for x in (110.0, 120.0, 130.0, 140.0):
        e += 10 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{x:.3f} Y100.000 E{e:.5f} F1200")
    result = simulate("\n".join(lines) + "\n")
    assert not [f for f in result.findings if f.code == "FLOATING_EXTRUSION"]


# ---------------------------------------------------------------------------
# Item 4 - geometric role inference
# ---------------------------------------------------------------------------


def test_type_comment_cannot_erase_a_top_surface_finding():
    top = simulate(_fast_skin("Top surface"))
    infill = simulate(_fast_skin("Internal infill"))

    assert _codes(top) == _codes(infill), (_codes(top), _codes(infill))
    assert any(code == "TOP_SKIN_RIPPLE" for code, _ in _codes(top))


def test_fake_brim_comment_cannot_silence_corner_warp():
    """A comment may hint, never overrule: brim is measured from the layers."""

    def slab(label_first_layer: bool) -> str:
        lines = list(HEAD)
        e = 0.0
        for index in range(5):
            lines.append(f"G1 Z{0.2 * (index + 1):.3f} F600")
            if index == 0 and label_first_layer:
                lines.append("; TYPE:Brim")
            elif index != 0:
                lines.append("; TYPE:Outer wall")
            lines.append("G1 X10 Y10 F6000")
            for x, y in ((190.0, 10.0), (190.0, 190.0), (10.0, 190.0), (10.0, 10.0)):
                e += 180 * 0.42 * 0.2 / 2.405
                lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
        return "\n".join(lines) + "\n"

    plain = simulate(slab(False))
    faked = simulate(slab(True))

    assert any(f.code == "CORNER_WARP_RISK" for f in plain.findings)
    assert [f.code for f in faked.findings] == [f.code for f in plain.findings]
    assert faked.stats["brim_detected"] is False


def test_brim_comment_cannot_silence_corner_warp_on_one_layer():
    """A single-layer plate has no geometric answer, so the comment gets none."""

    def plate(label: str) -> str:
        lines = list(HEAD) + [f"; TYPE:{label}", "G1 Z0.2 F600", "G1 X20 Y20 F6000"]
        e = 0.0
        for x, y in ((220.0, 20.0), (220.0, 220.0), (20.0, 220.0), (20.0, 20.0)):
            e += 200 * 0.42 * 0.2 / 2.405
            lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
        return "\n".join(lines) + "\n"

    plain = simulate(plate("Outer wall"))
    faked = simulate(plate("Brim"))
    assert any(f.code == "CORNER_WARP_RISK" for f in plain.findings)
    assert [f.code for f in faked.findings] == [f.code for f in plain.findings]
    assert faked.stats["brim_detected"] is False


def test_top_exposure_uses_the_final_heightmap():
    """A fast move buried under a later layer is not a top surface."""

    buried = list(HEAD) + ["G1 Z0.2 F600", "; TYPE:Top surface", "G1 X100 Y100 F6000",
                          "G1 X140 Y100 E6.0 F15000"]
    buried += ["G1 Z0.4 F600", "; TYPE:Solid infill", "G1 X100 Y100 F6000",
               "G1 X140 Y100 E12.0 F1200"]
    result = simulate("\n".join(buried) + "\n")
    assert not [f for f in result.findings if f.code == "TOP_SKIN_RIPPLE"]


# ---------------------------------------------------------------------------
# Round 2 - defects found by the benchmark lane
# ---------------------------------------------------------------------------


def _tower_and_pass(
    stop_x: float, *, top: float = 6.0, sweep_z: float = 1.0, size: float = 20.0
) -> str:
    """A 20 mm tower at (120,120), then a low pass at ``sweep_z`` to ``stop_x``."""

    lines = list(HEAD)
    layers = round(top / 0.2)
    e = 0.0
    for index in range(layers):
        lines.append(f"G1 Z{0.2 * (index + 1):.3f} F600")
        lines.append("G1 X120.000 Y120.000 F6000")
        for x, y in (
            (120.0 + size, 120.0),
            (120.0 + size, 120.0 + size),
            (120.0, 120.0 + size),
            (120.0, 120.0),
        ):
            e += size * 0.42 * 0.2 / 2.405
            lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
    lines.append("G1 X200.000 Y130.000 F6000")  # leave at the top, not the bed
    lines.append(f"G1 Z{sweep_z:.3f} F600")
    lines.append(f"G1 X{stop_x:.3f} Y130.000 F1200")
    return "\n".join(lines) + "\n"


def test_tight_clearance_fires_at_a_known_clearance():
    """Round 2, defect 1: the warning band is reachable and reports its value."""

    # gap 5 mm is the duct zone (24 mm reach), tower edge cell centre 140.5:
    # 166.5 - 140.5 - 24 = 2.0 mm of clearance, inside margin 1.5 + band 2.0.
    warn = simulate(_tower_and_pass(166.5), profile="bambu_p2s")
    tight = [f for f in warn.findings if f.code == "TIGHT_CLEARANCE"]
    assert tight, [f.code for f in warn.findings]
    assert tight[0].severity == "WARN"
    assert tight[0].metrics["clearance_mm"] == pytest.approx(2.0, abs=0.01)
    assert tight[0].metrics["margin_mm"] == 1.5
    assert tight[0].metrics["band_mm"] == 2.0
    # The reported point is the contacting edge (140.5), not the far edge (120.5).
    assert tight[0].x_mm == pytest.approx(140.5, abs=0.6)
    assert not [f for f in warn.findings if f.code == "COLLISION_TOOLHEAD"]

    close = simulate(_tower_and_pass(164.5), profile="bambu_p2s")
    hits = [f for f in close.findings if f.code == "COLLISION_TOOLHEAD"]
    assert hits, [f.code for f in close.findings]
    assert hits[0].metrics["clearance_mm"] == pytest.approx(0.0, abs=0.01)
    assert not [f for f in close.findings if f.code == "TIGHT_CLEARANCE"]

    clear = simulate(_tower_and_pass(170.0), profile="bambu_p2s")
    assert not [
        f
        for f in clear.findings
        if f.code in {"TIGHT_CLEARANCE", "COLLISION_TOOLHEAD"}
    ]


def test_rect_max_reports_the_contacting_edge():
    """Round 2, defect 2: a wide plateau reports the near edge, not the far one."""

    hm = simulator._HeightMap(256.0, 256.0, 1.0)
    hm.raster(120.0, 120.0, 10.0, 140.0, 120.0, 10.0)

    peak, near_x, _ = hm.rect_max(100.0, 100.0, 160.0, 140.0, near=(160.0, 120.0))
    _, far_x, _ = hm.rect_max(100.0, 100.0, 160.0, 140.0, near=(100.0, 120.0))

    assert peak == pytest.approx(10.0)
    assert near_x == pytest.approx(140.5, abs=0.6)
    assert far_x == pytest.approx(120.5, abs=0.6)
    assert near_x - far_x == pytest.approx(20.0, abs=1.2)


def test_z_only_move_is_inert_until_it_descends_into_printed_material():
    """Round 2, defect 3 (revised): a Z hop above the top cannot sweep into
    anything, but a G1 Z that drives the nozzle below the local printed top
    is a toolhead crash at a fixed XY and must be flagged."""

    lines = list(HEAD)
    e = 0.0
    for index in range(30):
        lines.append(f"G1 Z{0.2 * (index + 1):.3f} F600")
        lines.append("G1 X120.000 Y120.000 F6000")
        for x, y in ((140.0, 120.0), (140.0, 140.0), (120.0, 140.0), (120.0, 120.0)):
            e += 20 * 0.42 * 0.2 / 2.405
            lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
    # Pure Z moves at or above the 6 mm top: inert.
    lines.append("G1 Z8.000 F600")
    lines.append("G1 Z6.200 F600")

    above = simulate("\n".join(lines) + "\n", profile="bambu_p2s")
    assert not [
        f for f in above.findings if f.code in {"COLLISION_TOOLHEAD", "TIGHT_CLEARANCE"}
    ], [f.code for f in above.findings]

    # Control: descending to z=1 at the same XY drives 5.2 mm into the tower.
    lines.append("G1 Z1.000 F600")
    into = simulate("\n".join(lines) + "\n", profile="bambu_p2s")
    hits = [f for f in into.findings if f.code == "COLLISION_TOOLHEAD"]
    assert hits, [f.code for f in into.findings]
    assert hits[0].severity == "FAIL"
    assert hits[0].metrics["descent_mm"] == pytest.approx(5.2, abs=0.01)

    # And an XY move at that height still collides.
    lines.append("G1 X130.000 Y130.000 F1200")
    moving = simulate("\n".join(lines) + "\n", profile="bambu_p2s")
    assert [f for f in moving.findings if f.code == "COLLISION_TOOLHEAD"], [
        f.code for f in moving.findings
    ]


# ---------------------------------------------------------------------------
# Round 5 - comments must not launder model motion (verifier A1)
# ---------------------------------------------------------------------------


def _a1_span() -> str:
    """The verifier's 40 mm floating extrusion, no comments at all."""

    return "G21\nG90\nM83\nG1 Z4\nG1 X100 Y100\nG1 X140 Y100 E1.39709\n"


def _codes_of(result) -> set[str]:
    return {f.code for f in result.findings}


def test_a1_comment_markers_cannot_launder_a_floating_span():
    """All four probe variants fail, including both appended-marker forms."""

    base = _a1_span()
    cases = {
        "control": base,
        "append LAYER_CHANGE": base + ";LAYER_CHANGE\n",
        "prepend LAYER_CHANGE": ";LAYER_CHANGE\n" + base,
        "prepend LAYER_CHANGE + END": ";LAYER_CHANGE\n;EXECUTABLE_BLOCK_END\n" + base,
    }
    for name, text in cases.items():
        result = simulate(text)
        assert result.verdict == "FAIL", (name, result.verdict, _codes_of(result))
        assert "FLOATING_EXTRUSION" in _codes_of(result), (name, _codes_of(result))


def test_a1_comment_permutations_are_identical():
    """24 prefix/suffix comment permutations of the same span, one verdict."""

    base = _a1_span()
    marks = (
        ";LAYER_CHANGE",
        ";EXECUTABLE_BLOCK_END",
        ";TYPE:Start",
        ";TYPE:End",
        "M73 P0",
    )
    verdicts = set()
    for prefix in marks:
        for suffix in marks:
            text = f"{prefix}\n{base}{suffix}\n"
            result = simulate(text)
            verdicts.add((result.verdict, tuple(sorted(_codes_of(result)))))
    assert len(verdicts) == 1, verdicts
    assert verdicts == {("FAIL", ("FLOATING_EXTRUSION", "THIN_TALL_WALL_COLLAPSE"))}, verdicts


def test_a1_machine_start_block_is_still_excluded():
    """A real start block (purge off the bed + park) before a good model passes."""

    lines = [
        "G21", "G90", "M83",
        "; TYPE:Start",
        "G1 Z0.2 F600",
        "G1 X65.000 Y265.000 F6000",
        "G1 X100.000 Y265.000 E1.22222 F1200",
        "G1 X65.000 Y6.000 F6000",
        "; CHANGE_LAYER",
        "; TYPE:Outer wall",
        "G1 X100.000 Y100.000 F6000",
    ]
    for x, y in ((140.0, 100.0), (140.0, 140.0), (100.0, 140.0), (100.0, 100.0)):
        lines.append(f"G1 X{x:.3f} Y{y:.3f} E1.39709 F1200")
    result = simulate("\n".join(lines) + "\n")

    assert result.verdict == "PASS", (result.verdict, _codes_of(result))
    assert not [f for f in result.findings if f.code == "OUT_OF_BOUNDS"]
    house = result.stats["housekeeping"]
    assert house["count"] >= 1, house
    assert any(row["y"] == 265.0 for row in house["excluded"]), house


# ---------------------------------------------------------------------------
# Round 4 - translation invariance (critic R1 reopened)
# ---------------------------------------------------------------------------


def _translated_span(
    chunks: int,
    dx: float,
    dy: float,
    *,
    gap: float = 0.0,
    length: float = 40.0,
    z: float = 4.0,
) -> str:
    """A span at (100+dx, 100+dy), optionally cut into gapped beads."""

    segment = length / chunks
    lines = list(HEAD) + [
        "; TYPE:Outer wall",
        f"G1 Z{z:.3f} F600",
        f"G1 X{100 + dx:.4f} Y{100 + dy:.4f} F6000",
    ]
    e = 0.0
    x = 0.0
    for index in range(chunks):
        if gap and index:
            x += gap
            lines.append(f"G1 X{100 + dx + x:.4f} Y{100 + dy:.4f} F6000")
        x += segment
        e += segment * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{100 + dx + x:.4f} Y{100 + dy:.4f} E{e:.5f} F1200")
    return "\n".join(lines) + "\n"


OFFSETS = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 0.99)


def test_verdict_is_translation_invariant_for_a_defective_span():
    """36 shifts of one 40 mm defect: every verdict is FAIL, floating fires."""

    rows = []
    for resolution in (1.0, 0.5):
        for axis in ("X", "Y"):
            for offset in OFFSETS:
                dx, dy = (offset, 0.0) if axis == "X" else (0.0, offset)
                result = simulate(
                    _translated_span(10, dx, dy), grid_res_mm=resolution
                )
                codes = {f.code for f in result.findings}
                rows.append(
                    (resolution, axis, offset, result.verdict,
                     "FLOATING_EXTRUSION" in codes)
                )
    assert len(rows) == 36
    assert {row[3] for row in rows} == {"FAIL"}, rows
    assert all(row[4] for row in rows), rows


def test_gapped_beads_do_not_depend_on_origin_or_grid():
    """11 x 3.95 mm beads with 1.05 mm gaps: same verdict at any origin/grid.

    The gap is a real hole (wider than one bead), so each piece is under the
    4 mm minimum on its own.  What must not happen is the raster phase joining
    them; the same total as one continuous bead still fails.
    """

    verdicts = set()
    for resolution in (1.0, 0.5):
        for origin in (100.00, 100.05):
            result = simulate(
                _translated_span(
                    11, origin - 100.0, 0.0, gap=1.05, length=11 * 3.95
                ),
                grid_res_mm=resolution,
            )
            assert not [
                f for f in result.findings if f.code == "FLOATING_EXTRUSION"
            ], (resolution, origin, result.findings)
            verdicts.add(result.verdict)
    assert verdicts == {"PASS"}, verdicts

    # Control: the same length as one continuous bead is still a defect.
    continuous = simulate(_translated_span(1, 0.0, 0.0, length=53.95))
    assert any(f.code == "FLOATING_EXTRUSION" for f in continuous.findings)
    assert continuous.verdict == "FAIL"


def test_verdict_is_translation_invariant_for_a_supported_span():
    """Positive control: the same 36 shifts on a bed-supported span stay PASS."""

    rows = []
    for resolution in (1.0, 0.5):
        for axis in ("X", "Y"):
            for offset in OFFSETS:
                dx, dy = (offset, 0.0) if axis == "X" else (0.0, offset)
                result = simulate(
                    _translated_span(1, dx, dy, z=0.2), grid_res_mm=resolution
                )
                rows.append((resolution, axis, offset, result.verdict))
    assert len(rows) == 36
    assert {row[3] for row in rows} == {"PASS"}, rows


# ---------------------------------------------------------------------------
# Round 3 - machine housekeeping versus model geometry
# ---------------------------------------------------------------------------


def _model_with_purge(purge_extrudes: bool = False) -> str:
    """A 40 mm model square plus the slicer's purge line at Y=265."""

    lines = list(HEAD) + ["G1 Z0.2 F600", "G1 X100 Y100 F6000"]
    e = 0.0
    for x, y in ((140.0, 100.0), (140.0, 140.0), (100.0, 140.0), (100.0, 100.0)):
        e += 40 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
    # park travel out of the model, then the purge line itself
    lines.append("G1 X65.000 Y245.000 F6000")
    lines.append("G1 X65.000 Y265.000 F6000")
    if purge_extrudes:
        e += 35 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X100.000 Y265.000 E{e:.5f} F1200")
    lines.append("G1 X65.000 Y265.000 F6000")
    return "\n".join(lines) + "\n"


def test_housekeeping_purge_is_excluded_and_named():
    """Round 3: a purge line at Y=265 is not a model violation."""

    for extrudes in (False, True):
        result = simulate(_model_with_purge(extrudes))
        assert not [f for f in result.findings if f.code == "OUT_OF_BOUNDS"], (
            extrudes,
            [(f.code, f.x_mm, f.y_mm) for f in result.findings],
        )
        house = result.stats["housekeeping"]
        assert house["count"] >= 1
        named = [row for row in house["excluded"] if row["y"] == 265.0]
        assert named, house
        assert named[0]["code"] == "OUT_OF_BOUNDS"


def test_out_of_bounds_model_geometry_still_fails():
    """Round 3: an arm crossing the bed edge is model geometry, not housekeeping."""

    lines = list(HEAD) + ["G1 Z0.2 F600", "G1 X8 Y8 F6000"]
    e = 0.0
    cursor = [8.0, 8.0]

    def draw(x: float, y: float) -> None:
        nonlocal e
        e += ((x - cursor[0]) ** 2 + (y - cursor[1]) ** 2) ** 0.5 * 0.42 * 0.2 / 2.405
        lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
        cursor[:] = [x, y]

    for point in ((248.0, 8.0), (248.0, 248.0), (8.0, 248.0), (8.0, 8.0)):
        draw(*point)
    draw(248.0, 128.0)   # arm leaves the 252 mm usable area
    draw(268.0, 128.0)

    result = simulate("\n".join(lines) + "\n")
    hits = [f for f in result.findings if f.code == "OUT_OF_BOUNDS"]
    assert hits, [f.code for f in result.findings]
    # The reported point is on the arm, inside the part, not at the bed corner.
    assert hits[0].x_mm == pytest.approx(268.0, abs=0.1)
    assert hits[0].y_mm == pytest.approx(128.0, abs=0.1)
    assert result.stats["housekeeping"]["count"] == 0


def _tower_then_purge(purge_y: float) -> str:
    """A 30-layer tower near the edge, then a low purge line at ``purge_y``."""

    lines = list(HEAD)
    e = 0.0
    for index in range(30):
        lines.append(f"G1 Z{0.2 * (index + 1):.3f} F600")
        lines.append("G1 X90.000 Y230.000 F6000")
        for x, y in ((110.0, 230.0), (110.0, 250.0), (90.0, 250.0), (90.0, 230.0)):
            e += 20 * 0.42 * 0.2 / 2.405
            lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F1200")
    lines.append("G1 X65.000 Y265.000 F6000")  # leave at the top, then lower clear
    lines.append("G1 Z0.200 F600")
    e += 35 * 0.42 * 0.2 / 2.405
    lines.append(f"G1 X100.000 Y{purge_y:.3f} E{e:.5f} F1200")
    return "\n".join(lines) + "\n"


def test_purge_move_cannot_raise_a_collision():
    """Round 3: a housekeeping purge is skipped; the same move in-bed is not.

    The tower's face is at y=250, the purge at y=265: 15 mm, inside the duct's
    24 mm reach at the 5.8 mm gap, so the check is potent at that geometry.
    """

    housekeeping = simulate(_tower_then_purge(265.0))
    assert not [
        f
        for f in housekeeping.findings
        if f.code in {"COLLISION_TOOLHEAD", "COLLISION_GANTRY"}
    ], [f.code for f in housekeeping.findings]
    assert housekeeping.stats["housekeeping"]["count"] >= 1

    in_bed = simulate(_tower_then_purge(250.0))
    assert [f for f in in_bed.findings if f.code == "COLLISION_TOOLHEAD"], [
        f.code for f in in_bed.findings
    ]


# ---------------------------------------------------------------------------
# Item 5 - one authority, fail closed
# ---------------------------------------------------------------------------


def test_gate_reports_a_single_authoritative_ok_and_matching_counts():
    receipt = compare.admissibility_gate(simulate(_midair_span(1)))
    assert receipt["decision"] == "BLOCK"
    assert receipt["ok"] is False
    assert receipt["exit_code"] == 3
    assert receipt["finding_counts"]["error"] >= 1
