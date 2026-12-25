# PrintGuard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cjchanh/printguard/blob/main/colab/PrintGuard_Quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Runtime dependencies: 0](https://img.shields.io/badge/runtime%20deps-0-brightgreen.svg)](#zero-runtime-dependencies)

**Catch the crash before the printer does.**

PrintGuard is a fast 2.5D physics simulator for sliced `.gcode` and `.3mf`
files. It streams every move once, keeps a printed-height map of the bed, and
reports the failures that a slicer preview hides: toolhead and gantry
collisions, mid-air extrusion, thin purge on a polymer swap, top-skin ripple,
short layer cooling, tip-over risk, over-flow, and bed bounds.

Every finding carries a severity, a layer, a position, and a suggested repair.
The same engine powers the pre-print auto-fixer, the hollow-frame bed packer,
the admissibility gate, and the **Nozzy 3D Cinema** HTML inspector.

- **Zero runtime dependencies.** Pure Python standard library.
- **One file in, a verdict out.** `printguard gate part.gcode` exits `3` when
  the job is not admissible.
- **Six demo jobs.** Every check has a small, deterministic scenario.
- **Runs in Colab.** One click, no local install.
- **Deterministic.** No timestamps, no network, no telemetry, no random order.

## Fork notes (AlexsCodingAgent/printguard)

This fork fixes defects found while checking real OrcaSlicer output for a
FlashForge Creator 5 Pro and synthetic collision jobs:

- **Layer count:** `;BEFORE_LAYER_CHANGE` / `;AFTER_LAYER_CHANGE` no longer
  count as extra layers (an Orca 2.5.3 120-layer print reported 362).
- **Swept collisions:** the toolhead/gantry test now covers the whole moved
  segment, not only its endpoint, so a long travel that crosses a tall feature
  and ends clear of it is caught.
- **Z descents:** a pure `G1 Z` that drives the nozzle below the local printed
  top at a fixed XY is now a `COLLISION_TOOLHEAD` (an absolute `G1 Z10` park
  move is caught on the descent itself, not only on a following XY move).
- **Bridge features:** runs the slice tags `Bridge` / `Internal Bridge` are
  allowed up to 16 mm; untagged runs still fail at 4 mm.
- **Per-tool materials:** the volumetric-flow limit and material label come
  from the active tool's filament, not always `materials[0]`. Positional
  `; filament_type = PETG;PETG;PLA;PLA` headers keep their slot order.
- **`flashforge_c5p` profile:** 256³ bed, usable 0..256, PLA 12 / PETG 18
  mm³/s (from `machine_c5_safe.json` + `fil_c5_slot*.json`), independent
  toolheads: no AMS purge warnings and no prime-tower-required drift failure.
  Shroud zones are the wide generic CoreXY values until the C5P toolhead is
  calipered.

## The Nozzy 3D Cinema inspector

`printguard sim part.gcode --html tracker.html` writes a single standalone HTML5
inspector (`mode="3d"` by default, or `mode="2d"` for top-down view). Open it
from disk, from a notebook, or inline inside Colab:

- **WebGL1 + automatic Canvas3D fallback.** Hardware-accelerated 3D toolpath
  rendering with a pure software 3D perspective painter's-sorted fallback if
  WebGL is unavailable or context-lost.
- **Moving gantry & 4-zone asymmetric shroud.** Watch the twin Y-rails,
  X-gantry bar, nozzle tip cone, silicone sock, asymmetric duct shroud, and
  clearance wireframes (**Zones**) sweep across the CoreXY enclosure.
- **Camera presets.** Switch smoothly between **3D Orbit**, **Follow Nozzy**,
  **Nozzle Cam**, **Gantry Side**, and **2D Top**, plus **Turntable** spin and
  **Reset View** (`R`).
- **Shaders & height terrain.** Toggle **AMS Color**, **Height Z**, or
  **Speed / Risk** coloring, **Ghost Mesh** 3D terrain, **Travels**, and
  **Auto-slow**.
- **Crash cinema & opt-in SFX.** **Jump to Next Crash** (`N`), **Replay Crash**
  slow-mo lead-in, **GO CRAZY 500x**, velocity-streaked 3D sparks, extruded
  ribbon spaghetti, victory confetti, comic speech bubbles, and opt-in Web
  Audio **SFX** (off until clicked).
- **100% offline & XSS-hardened.** Zero network calls or external assets;
  embedded JSON escapes `<`, `>`, `&`, and line separators, and the client script
  uses `textContent` and `createElement` only.

The same inspector renders inside an isolated `740px` `srcdoc` iframe in the
Colab quickstart.

## The 10 physics checks

PrintGuard runs 10 load-bearing physics checks, plus seven secondary quality
checks.

| Severity | Code | What it catches | Trigger |
| --- | --- | --- | --- |
| FAIL | `COLLISION_TOOLHEAD` | Duct, sock, or nozzle cone hits printed material | Obstacle inside the four-zone envelope plus the safety pad |
| FAIL | `COLLISION_GANTRY` | The X gantry passes below printed material | Obstacle taller than the gantry band below the nozzle |
| WARN | `TIGHT_CLEARANCE` | Toolhead passes too close to a part | Clearance below the profile safety margin |
| FAIL | `FLOATING_EXTRUSION` | Material is extruded in mid-air | Unsupported run over 4 mm (up to 16 mm when the slice tags it Bridge / Internal Bridge) |
| WARN | `TOP_SKIN_RIPPLE` | Top skin prints too fast and ripples | Over 205 mm/s, or over 90 mm/s with dark filament |
| WARN | `BED_ADHESION_TIPOVER` | Tall narrow part tips or peels | Height above 30 mm and height/footprint over 3.5 |
| FAIL | `OVER_VOLUMETRIC_FLOW` | Hotend cannot melt the requested flow | Flow above the profile limit (21 mm3/s PLA, 12 mm3/s PETG on a P2S) |
| WARN | `SHORT_LAYER_COOL_TIME` | Layer finishes before it can cool | Under 6 s per layer once the part is above Z=8 mm |
| FAIL | `LOW_FLUSH_POLYMER_MIX` | A polymer swap gets too little purge | Under 700 mm3 between different polymer families |
| FAIL | `OUT_OF_BOUNDS` | Nozzle leaves the usable bed | Any extrusion outside the usable X/Y/Z volume |

Secondary checks: `CORNER_WARP_RISK`, `CHAMBER_WARP_RISK`,
`SEAM_UNDER_EXTRUSION`, `VFA_RINGING_RISK`, `HIGH_PURGE_RATIO`,
`RAPID_RETRACTION_HEAT_CREEP`, and `NO_MOVES`.

## Six demo scenarios

`printguard demo` simulates all six jobs and writes a heat map plus a Nozzy
tracker for each one. The gallery is also the fastest way to see every check
fire without a slicer.

| Scenario | Shows | Verdict |
| --- | --- | --- |
| `clean_cube` | A clean 50 x 50 x 6 mm cube | PASS |
| `floating_arch` | A 15 mm arch printed in mid-air at Z=15 mm | FAIL, `FLOATING_EXTRUSION` |
| `gantry_crash` | A 20 mm hollow frame and a 40 mm spire, hit by a low-Z cross-bed move on 15 layers | FAIL, `COLLISION_GANTRY` and `COLLISION_TOOLHEAD` |
| `fast_dark_top_skin` | Top skin at 200 mm/s on dark filament | WARN, `TOP_SKIN_RIPPLE` |
| `low_flush_petg` | PLA to PETG with 150 mm of purge (360 mm3) | FAIL, `LOW_FLUSH_POLYMER_MIX` |
| `tall_tipover_spire` | A 12 x 12 x 76 mm spire printed fast | WARN, `SHORT_LAYER_COOL_TIME` and `BED_ADHESION_TIPOVER` |

```bash
printguard demo --out-dir printguard_demo
```

```
printguard_demo/
  clean_cube_heatmap.png        clean_cube_tracker.html
  floating_arch_heatmap.png     floating_arch_tracker.html
  gantry_crash_heatmap.png      gantry_crash_tracker.html
  fast_dark_top_skin_heatmap.png   fast_dark_top_skin_tracker.html
  low_flush_petg_heatmap.png    low_flush_petg_tracker.html
  tall_tipover_spire_heatmap.png   tall_tipover_spire_tracker.html
  gallery.json
```

## Install

```bash
git clone https://github.com/cjchanh/printguard.git
cd printguard
pip install -e .
```

Python 3.10 or newer. There are no required runtime dependencies. The `viz`
and `dev` extras are optional, and the code has a pure-Python fallback for every
path, so a bare `pip install -e .` is enough for the CLI, the simulator, the
fixer, the packer, and both renderers.

## CLI quickstart

```bash
# What printers are built in?
printguard profiles

# Simulate a job and render both outputs
printguard sim part.gcode --profile bambu_p2s --heatmap heatmap.png --html tracker.html

# Dark filament lowers the ripple-free top-skin limit
printguard sim part.gcode --dark

# Gate a job for a pipeline: 0 pass/warn, 3 block, 2 error
printguard gate part.gcode --max-risk warn

# Non-destructive repair: writes part_fixed.gcode, never edits the input
printguard fix part.gcode -o part_fixed.gcode

# Pack parts around hollow frames, one plate at a time
printguard pack frame.stl mount.stl --gap 6.0

# Compare cost and risk between two slices
printguard diff before.gcode after.gcode --delta-png delta.png

# Batch a whole plate set
printguard batch plate_1.gcode plate_2.gcode --json

# Machine-readable output for any command
printguard sim part.gcode --json
```

Exit codes are stable.

| Code | Meaning |
| --- | --- |
| `0` | The command ran; the result is inside the permitted risk |
| `2` | Bad input, unreadable file, or an unsupported argument |
| `3` | A `gate` block, or a FAIL with `--fail-on-error` |

`printguard gate` returns the receipt's own `exit_code`, so a CI step can call
it directly.

## Python API

```python
from printguard import simulate, render_heatmap_png, render_html_inspector

result = simulate("part.gcode", profile="bambu_p2s", dark_filament=True)

print(result.verdict)                 # PASS, WARN, or FAIL
print(result.layer_count, result.move_count)
for finding in result.findings:
    print(finding.severity, finding.code, finding.layer, finding.message)

render_heatmap_png(result, "heatmap.png")
render_html_inspector(result, "tracker.html", title="part.gcode")
```

```python
from printguard import admissibility_gate, fix_gcode

receipt = admissibility_gate("part.gcode", max_risk="warn")
print(receipt["decision"], receipt["exit_code"], receipt["input_sha256"])

report = fix_gcode("part.gcode", "part_fixed.gcode")
print(report.before_verdict, "->", report.after_verdict, report.changes)
```

```python
from printguard import batch_simulate, diff_simulations, pack_parts

plan = pack_parts(["frame.stl", "mount.stl"], profile="bambu_p2s", gap_mm=6.0)
print(plan.strategy, len(plan.plates))
for plate in plan.plates:
    for placement in plate["placements"]:
        print(placement["name"], placement["x_mm"], placement["y_mm"])

delta = diff_simulations("before.gcode", "after.gcode", delta_png_path="delta.png")
print(delta["delta_time_s"], delta["delta_cost_usd"], delta["new_findings"])

summary = batch_simulate(["plate_1.gcode", "plate_2.gcode"], profile="bambu_p2s")
print(summary["summary"])
```

```python
from printguard.demo import build_demo_gcode, run_demo_gallery

gcode = build_demo_gcode("gantry_crash")      # any of the six scenarios
gallery = run_demo_gallery("printguard_demo")  # writes PNGs and trackers
for entry in gallery["scenarios"]:
    print(entry["scenario"], entry["verdict"], entry["findings"])
```

## Printer profiles

Nine profiles ship with the package. Each one carries the bed size, the usable
volume, the four-zone toolhead envelope, flow limits, acceleration, and the
machine VFA band.

| Profile id | Printer | Bed (mm) | Usable (mm) | Gantry band starts | Max flow PLA / PETG (mm3/s) |
| --- | --- | --- | --- | --- | --- |
| `bambu_p2s` | Bambu Lab P2S | 256 x 256 x 256 | 248 x 248 x 250 | Z 25 mm | 21 / 12 |
| `bambu_p1s` | Bambu Lab P1S | 256 x 256 x 256 | 248 x 248 x 250 | Z 26 mm | 21 / 12 |
| `bambu_x1c` | Bambu Lab X1 Carbon | 256 x 256 x 256 | 248 x 248 x 250 | Z 26 mm | 21 / 12 |
| `bambu_a1` | Bambu Lab A1 | 256 x 256 x 256 | 248 x 248 x 250 | Z 20 mm | 18 / 10 |
| `bambu_a1_mini` | Bambu Lab A1 mini | 180 x 180 x 180 | 172 x 172 x 175 | Z 18 mm | 16 / 9 |
| `prusa_mk4s` | Prusa MK4S | 250 x 210 x 220 | 240 x 200 x 215 | Z 22 mm | 22 / 13 |
| `voron_24_350` | Voron 2.4 350 | 350 x 350 x 330 | 340 x 340 x 325 | Z 24 mm | 25 / 14 |
| `generic_corexy_256` | Generic CoreXY 256 | 256 x 256 x 256 | 248 x 248 x 248 | Z 26 mm | 18 / 10 |
| `flashforge_c5p` | FlashForge Creator 5 Pro | 256 x 256 x 256 | 256 x 256 x 256 | Z 26 mm | 12 / 18 |

Short aliases work too: `--profile p2s`, `--profile mk4s`, `--profile voron`,
`--profile c5p`.

## How it works

1. **Parse once.** The parser resolves `M82`/`M83`, absolute and relative
   motion, `G2`/`G3` arcs, `; CHANGE_LAYER`, `; TYPE:`, `M620`/`T` flush events,
   and the plate G-code inside a `.3mf` ZIP archive. Archive members are
   validated and size-capped.
2. **Rasterise height.** Every extrusion paints a 1 mm printed-height map, with
   a 4 mm max-pooled mirror for fast swept-volume queries.
3. **Test the toolhead.** The nozzle tip, silicone sock, duct shroud, and X
   gantry are axis-aligned zones measured upward from the tip. A move that
   passes under taller material is checked against the correct zone.
4. **Report and repair.** Findings are sorted by severity, layer, and code. The
   fixer rewrites only the unsafe lines and re-simulates the result.

The model is 2.5D by design. It reasons about printed height, not a full solid
mesh, so it does not judge overhang angle or part rotation. It does catch the
failures that a height map can prove, quickly and deterministically.

## Zero runtime dependencies

- **Standard library only.** `json`, `math`, `struct`, `zlib`, `zipfile`,
  `hashlib`, `dataclasses`, and `pathlib`.
- **PNG by hand.** The heat map is encoded with `zlib` and `struct`, so Pillow
  is not needed.
- **HTML by hand.** The 3D inspector is one offline file with inline WebGL1 +
  Canvas3D fallback and embedded JSON.
- **Optional speed-ups.** If `numpy` is already installed, the simulator uses
  it for one bulk reshape. Every path has a pure-Python fallback.
- **No network calls, no telemetry, no user-specific paths.**

## Development

```bash
python3 -m pytest -q
python3 -m py_compile src/printguard/demo.py src/printguard/cli.py
python3 -m json.tool colab/PrintGuard_Quickstart.ipynb > /dev/null
```

Project layout:

```
src/printguard/
  parser.py      G-code and 3MF parsing
  profiles.py    printer profiles and four-zone toolhead geometry
  simulator.py   physics, collision, purge, and cooling checks
  fixer.py       non-destructive repair
  packer.py      STL inspection and hollow-frame bed packing
  compare.py     cost, diff, batch, and admissibility gate
  viewer3d.py    standalone 3D WebGL1 + Canvas3D Nozzy Cinema HTML generator
  visualize.py   PNG heat maps, delta maps, and inspector delegation
  demo.py        six demo jobs and the gallery
  cli.py         the printguard command
colab/
  PrintGuard_Quickstart.ipynb
tests/
```

## License

MIT. See [LICENSE](LICENSE).
