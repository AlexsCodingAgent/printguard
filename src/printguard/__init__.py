"""PrintGuard: fast 2.5D G-code physics, 4-zone toolhead collision simulation,
hollow-frame bed packing, pre-print auto-fixing, and zero-dependency rendering.

The public surface is re-exported here so ``import printguard`` is enough for
notebook and CLI use.  Every symbol below is pure standard library; optional
speed-ups (numpy) are detected at runtime and never required.
"""

from __future__ import annotations

__version__ = "0.1.0"

# -- profiles ---------------------------------------------------------------
from .profiles import (
    PrinterProfile,
    ToolheadZone,
    get_profile,
    list_profiles,
)

# -- parser -----------------------------------------------------------------
from .parser import (
    FlushEvent,
    Move,
    ParsedGcode,
    load_gcode_or_3mf,
    parse_gcode,
)

# -- simulator --------------------------------------------------------------
from .simulator import (
    CAMERA_VISIBLE_CODES,
    CHECK_CODES,
    Finding,
    SimulationResult,
    VisionLabelRefused,
    VISION_REFUSED_CODES,
    active_at_layer_ranges,
    emit_vision_label,
    simulate,
    vision_label_manifest,
    vision_labels,
)

# -- fixer ------------------------------------------------------------------
from .fixer import (
    FixReport,
    fix_gcode,
)

# -- packer -----------------------------------------------------------------
from .packer import (
    PackPlan,
    StlPart,
    inspect_stl,
    pack_parts,
)

# -- compare ----------------------------------------------------------------
from .compare import (
    admissibility_gate,
    batch_simulate,
    canonical_digest,
    diff_simulations,
    estimate_cost,
)

# -- visualization ----------------------------------------------------------
from .visualize import (
    render_3d_html_inspector,
    render_delta_png,
    render_heatmap_png,
    render_html_inspector,
)

# -- demos ------------------------------------------------------------------
# ``run_demo_gallery`` lives with the scenario builders so the gallery and the
# ``DEMO_SCENARIOS`` tuple can never drift apart.
from .demo import DEMO_SCENARIOS, build_demo_gcode, run_demo_gallery

__all__ = [
    "__version__",
    # profiles
    "ToolheadZone",
    "PrinterProfile",
    "get_profile",
    "list_profiles",
    # parser
    "Move",
    "FlushEvent",
    "ParsedGcode",
    "load_gcode_or_3mf",
    "parse_gcode",
    # simulator
    "Finding",
    "SimulationResult",
    "CAMERA_VISIBLE_CODES",
    "VISION_REFUSED_CODES",
    "VisionLabelRefused",
    "active_at_layer_ranges",
    "emit_vision_label",
    "vision_label_manifest",
    "vision_labels",
    "simulate",
    "CHECK_CODES",
    # fixer
    "FixReport",
    "fix_gcode",
    # packer
    "StlPart",
    "PackPlan",
    "inspect_stl",
    "pack_parts",
    # compare
    "estimate_cost",
    "diff_simulations",
    "batch_simulate",
    "admissibility_gate",
    "canonical_digest",
    # visualize
    "render_heatmap_png",
    "render_delta_png",
    "render_html_inspector",
    "render_3d_html_inspector",
    # demos
    "DEMO_SCENARIOS",
    "build_demo_gcode",
    "run_demo_gallery",
]

