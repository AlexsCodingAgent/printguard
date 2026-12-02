"""PrintGuard: fast 2.5D G-code physics, 4-zone toolhead collision simulation,
hollow-frame bed packing, pre-print auto-fixing, and zero-dependency rendering.

The public surface is re-exported here so ``import printguard`` is enough for
notebook and CLI use.  Every symbol below is pure standard library; optional
speed-ups (numpy) are detected at runtime and never required.
"""

from __future__ import annotations

import importlib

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
    CHECK_CODES,
    Finding,
    SimulationResult,
    simulate,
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
    diff_simulations,
    estimate_cost,
)

# -- visualization ----------------------------------------------------------
from .visualize import (
    render_3d_html_inspector,
    render_delta_png,
    render_heatmap_png,
    render_html_inspector,
    run_demo_gallery,
)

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
    # visualize
    "render_heatmap_png",
    "render_delta_png",
    "render_html_inspector",
    "render_3d_html_inspector",
    "run_demo_gallery",
]


def __getattr__(name: str):
    """Lazily resolve the optional ``printguard.demo`` module.

    ``import printguard`` never depends on ``demo`` existing: the submodule is
    imported on first access, so a notebook build without it still loads and a
    build that ships it exposes it with no extra wiring.
    """

    if name == "demo":
        try:
            return importlib.import_module(".demo", __name__)
        except ImportError as exc:  # pragma: no cover - only before demo lands
            raise AttributeError(
                "printguard.demo is not available in this build"
            ) from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
