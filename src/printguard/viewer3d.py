"""Zero-dependency 3D WebGL + Canvas3D Nozzy Cinema inspector for PrintGuard.

Generates a completely self-contained, offline HTML5 inspector embedding
simulation traces, sanitized four-zone toolhead geometry, heightmap terrain,
and an interactive dual-canvas WebGL1 + software Canvas3D renderer.

Security invariants:
- No external scripts, fonts, stylesheets, or network URLs.
- No private host paths or machine addresses.
- All user-controlled strings in HTML markup are escaped with ``html.escape``.
- Embedded JSON escapes ``<``, ``>``, ``&``, and line/paragraph separators so
  crafted names or finding messages cannot break out of ``<script>``.
- The client script uses ``textContent`` and ``document.createElement`` only,
  with zero raw markup injection or dynamic string code evaluation.
"""

from __future__ import annotations

import html as _html
import json
import math
import re
from pathlib import Path

from .simulator import SimulationResult

__all__ = [
    "build_viewer_payload",
    "render_3d_html_inspector",
]

_MAX_FINDINGS = 400
_MAX_FRAMES = 20000
_MAX_ZONES = 16
_MAX_BED_MM = 2000.0
_GRID_LIMIT = 72
_UNSAFE_JS_KEYS = frozenset({"__proto__", "constructor", "prototype"})


def _field(obj, name, default=None):
    """Read ``name`` from a dataclass-like object or a plain mapping."""

    if isinstance(obj, dict):
        value = obj.get(name, None)
    else:
        value = getattr(obj, name, None)
    return default if value is None else value


def _finite(value, default: float = 0.0) -> float:
    """Coerce ``value`` to a finite float, falling back to ``default``."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _maybe_finite(value) -> float | None:
    """Return a finite float, or ``None`` when missing or non-finite."""

    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pos_finite(value, default: float) -> float:
    """Coerce ``value`` to a strictly positive finite float."""

    number = _finite(value, default)
    return number if number > 0.0 else float(default)


def _safe_source_name(value) -> str:
    """Strip host directory prefixes while preserving synthetic tags like ``<text>``."""

    text = str(value or "")
    if not text:
        return ""
    if "<" not in text and ">" not in text:
        if "/" in text or "\\" in text:
            tail = text.replace("\\", "/").rstrip("/")
            if "/" in tail:
                tail = tail.rsplit("/", 1)[-1]
            return tail or text
        return text
    cleaned = re.sub(r"^(?:[A-Za-z]:)?(?:[^<>]*[/\\])+", "", text)
    return cleaned or text


def _json_for_script(payload) -> str:
    """Serialise ``payload`` so it can never terminate the script element."""

    text = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=str,
    )
    return (
        text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _coarse_grid(grid, limit: int = _GRID_LIMIT):
    """Downsample heightmap grid to at most ``limit x limit`` finite values."""

    if not isinstance(grid, (list, tuple)) or not grid:
        return [], 0.0
    rows = len(grid)
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if cols == 0:
        step_probe = max(1, rows // limit)
        for r_idx in range(0, rows, step_probe):
            row_val = grid[r_idx]
            if isinstance(row_val, (list, tuple)) and len(row_val) > cols:
                cols = len(row_val)
    if rows == 0 or cols == 0:
        return [], 0.0
    step_y = max(1, int(math.ceil(rows / float(limit))))
    step_x = max(1, int(math.ceil(cols / float(limit))))
    sub_step_y = max(1, step_y // 4)
    sub_step_x = max(1, step_x // 4)
    coarse = []
    peak = 0.0
    for row in range(0, rows, step_y):
        out_row = []
        row_end = min(rows, row + step_y)
        for col in range(0, cols, step_x):
            col_end = min(cols, col + step_x)
            best = 0.0
            for sub_row in range(row, row_end, sub_step_y):
                line = grid[sub_row]
                if not isinstance(line, (list, tuple)):
                    continue
                line_len = len(line)
                for sub_col in range(col, min(line_len, col_end), sub_step_x):
                    value = _finite(line[sub_col], 0.0)
                    if value > best:
                        best = value
            out_row.append(round(best, 2))
            if best > peak:
                peak = best
        coarse.append(out_row)
    return coarse, round(peak, 3)


def _sanitize_zone(zone, bed_z: float) -> dict:
    """Return a finite-clamped toolhead zone dict safe for strict JSON."""

    z_min = _finite(_field(zone, "z_min_mm", 0.0), 0.0)
    if z_min < 0.0:
        z_min = 0.0
    z_min = min(z_min, _MAX_BED_MM)
    z_max_raw = _field(zone, "z_max_mm", bed_z)
    z_max = _finite(z_max_raw, bed_z)
    if z_max < z_min:
        z_max = max(z_min, bed_z)
    z_max = min(z_max, _MAX_BED_MM)

    def _reach(attr: str) -> float:
        val = _finite(_field(zone, attr, 999.0), 999.0)
        if val < 0.0:
            return 0.0
        return min(val, _MAX_BED_MM)

    return {
        "name": str(_field(zone, "name", "zone") or "zone"),
        "z_min_mm": round(z_min, 3),
        "z_max_mm": round(z_max, 3),
        "dx_neg_mm": round(_reach("dx_neg_mm"), 3),
        "dx_pos_mm": round(_reach("dx_pos_mm"), 3),
        "dy_neg_mm": round(_reach("dy_neg_mm"), 3),
        "dy_pos_mm": round(_reach("dy_pos_mm"), 3),
    }


def _profile_geometry(sim, profile_id: str, bed_x: float, bed_y: float):
    """Resolve ``bed_z``, ``usable``, and sanitized ``zones``."""

    profile = None
    if profile_id:
        try:
            from .profiles import get_profile

            profile = get_profile(profile_id)
        except Exception:
            profile = None

    bed_z_raw = _field(sim, "bed_z_mm", None)
    if bed_z_raw is None and profile is not None:
        bed_z_raw = getattr(profile, "bed_z_mm", None)
    bed_z = min(_pos_finite(bed_z_raw, max(bed_x, bed_y, 256.0)), _MAX_BED_MM)

    raw_usable = _field(sim, "usable", None)
    if raw_usable is None and profile is not None:
        try:
            raw_usable = profile.usable_bounds_xy()
        except Exception:
            raw_usable = None
    defaults = (0.0, 0.0, bed_x, bed_y)
    if isinstance(raw_usable, (list, tuple)) and len(raw_usable) >= 4:
        usable = [
            round(_finite(raw_usable[idx], defaults[idx]), 3)
            for idx in range(4)
        ]
    else:
        usable = [0.0, 0.0, round(bed_x, 3), round(bed_y, 3)]

    raw_zones = _field(sim, "zones", None)
    if raw_zones:
        zone_iter = raw_zones
    elif profile is not None:
        zone_iter = getattr(profile, "zones", ()) or ()
    else:
        zone_iter = ()
    zones = [_sanitize_zone(zone, bed_z) for _, zone in zip(range(_MAX_ZONES), zone_iter)]
    return bed_z, usable, zones


def _normalize_frame(item) -> dict:
    sev = _field(item, "sev", None)
    code = _field(item, "code", None)
    return {
        "l": int(_finite(_field(item, "l", 0), 0)),
        "x0": _finite(_field(item, "x0", 0.0), 0.0),
        "y0": _finite(_field(item, "y0", 0.0), 0.0),
        "z0": _finite(_field(item, "z0", 0.0), 0.0),
        "x1": _finite(_field(item, "x1", 0.0), 0.0),
        "y1": _finite(_field(item, "y1", 0.0), 0.0),
        "z1": _finite(_field(item, "z1", 0.0), 0.0),
        "t": _finite(_field(item, "t", 0.0), 0.0),
        "tr": int(_finite(_field(item, "tr", 0), 0)) % 16,
        "spd": max(0.0, _finite(_field(item, "spd", 0.0), 0.0)),
        "flw": max(0.0, _finite(_field(item, "flw", 0.0), 0.0)),
        "sev": None if sev is None else str(sev),
        "code": None if code is None else str(code),
    }


def _stride_pick(indices: list[int], count: int) -> list[int]:
    if count <= 0 or not indices:
        return []
    n = len(indices)
    if n <= count:
        return list(indices)
    if count == 1:
        return [indices[0]]
    return [
        indices[int(round(k * (n - 1) / float(count - 1)))]
        for k in range(count)
    ]


def _frame_records(sim) -> list[dict]:
    """Normalize ``animation_trace`` entries into bounded, sorted finite dicts."""

    raw = _field(sim, "animation_trace", []) or []
    if not isinstance(raw, (list, tuple)):
        raw = list(raw)
    n_raw = len(raw)
    if n_raw <= _MAX_FRAMES:
        frames = [_normalize_frame(item) for item in raw]
    else:
        critical_fail = []
        critical_other = []
        normal = []
        for pos, item in enumerate(raw):
            sev = _field(item, "sev", None)
            sev_up = str(sev).upper() if sev is not None else ""
            if sev_up == "FAIL":
                critical_fail.append(pos)
            elif sev_up in ("WARN", "SWAP"):
                critical_other.append(pos)
            else:
                normal.append(pos)
        if len(critical_fail) >= _MAX_FRAMES:
            chosen = _stride_pick(critical_fail, _MAX_FRAMES)
        elif len(critical_fail) + len(critical_other) >= _MAX_FRAMES:
            rem = _MAX_FRAMES - len(critical_fail)
            chosen = sorted(critical_fail + _stride_pick(critical_other, rem))
        else:
            critical = critical_fail + critical_other
            rem = _MAX_FRAMES - len(critical)
            chosen = sorted(critical + _stride_pick(normal, rem))
        frames = [_normalize_frame(raw[pos]) for pos in chosen]
    frames.sort(key=lambda frame: (frame["l"], frame["t"]))
    return frames


def _finding_records(sim) -> list[dict]:
    """Normalize findings into finite, layer-sorted records."""

    raw = _field(sim, "findings", []) or []
    records = []
    for item in raw:
        raw_x = _field(item, "x_mm", _field(item, "x", None))
        raw_y = _field(item, "y_mm", _field(item, "y", None))
        raw_z = _field(item, "z_mm", _field(item, "z", None))
        fx = _maybe_finite(raw_x)
        fy = _maybe_finite(raw_y)
        fz = _maybe_finite(raw_z)
        has_coords = fx is not None and fy is not None
        x_val = max(-1e6, min(1e6, fx)) if fx is not None else 0.0
        y_val = max(-1e6, min(1e6, fy)) if fy is not None else 0.0
        z_val = max(-1e6, min(1e6, fz)) if fz is not None else 0.0
        records.append(
            {
                "code": str(_field(item, "code", "") or ""),
                "severity": str(_field(item, "severity", "") or ""),
                "layer": int(_finite(_field(item, "layer", 0), 0)),
                "x": x_val,
                "y": y_val,
                "z": z_val,
                "hasCoords": has_coords,
                "message": str(_field(item, "message", "") or ""),
                "suggestion": str(_field(item, "suggestion", "") or ""),
            }
        )
    records.sort(key=lambda item: (item["layer"], item["code"]))
    return records[:_MAX_FINDINGS]


def _sanitize_check_counts(raw) -> dict[str, int]:
    """Ensure ``check_counts`` contains only finite integer values and safe keys."""

    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, int] = {}
    for key, val in raw.items():
        skey = str(key)
        if skey in _UNSAFE_JS_KEYS:
            continue
        cleaned[skey] = int(_finite(val, 0))
    return cleaned


def build_viewer_payload(
    sim: SimulationResult,
    *,
    title: str | None = None,
    source_name: str | None = None,
    mode: str = "3d",
) -> dict:
    """Build the JSON-safe payload for the 3D WebGL + Canvas3D Nozzy inspector."""

    bed_x = min(_pos_finite(_field(sim, "bed_x_mm", 256.0), 256.0), _MAX_BED_MM)
    bed_y = min(_pos_finite(_field(sim, "bed_y_mm", bed_x), bed_x), _MAX_BED_MM)
    profile_id = str(_field(sim, "profile_id", "") or "")
    verdict = str(_field(sim, "verdict", "PASS") or "PASS").upper()
    raw_name = source_name if source_name is not None else _field(sim, "source_name", "")
    name = _safe_source_name(raw_name)
    view_mode = "2d" if str(mode or "3d").strip().lower() == "2d" else "3d"

    bed_z, usable, zones = _profile_geometry(sim, profile_id, bed_x, bed_y)
    frames = _frame_records(sim)
    findings = _finding_records(sim)
    grid, grid_peak = _coarse_grid(_field(sim, "heightmap_grid", []) or [])

    stats = _field(sim, "stats", {}) or {}
    z_cap = max(bed_z * 2.0, 1000.0)
    max_z = min(z_cap, max(0.0, _finite(_field(stats, "bed_max_z_mm", 0.0), 0.0)))
    for frame in frames:
        if frame["flw"] > 0.0:
            if 0.0 <= frame["z1"] <= z_cap and frame["z1"] > max_z:
                max_z = frame["z1"]
            if 0.0 <= frame["z0"] <= z_cap and frame["z0"] > max_z:
                max_z = frame["z0"]
    if max_z <= 0.0:
        for frame in frames:
            if 0.0 <= frame["z1"] <= z_cap and frame["z1"] > max_z:
                max_z = frame["z1"]
            if 0.0 <= frame["z0"] <= z_cap and frame["z0"] > max_z:
                max_z = frame["z0"]

    if not frames:
        fallback = findings[0] if findings else None
        if fallback and fallback["hasCoords"]:
            fx = max(-1e6, min(1e6, float(fallback["x"])))
            fy = max(-1e6, min(1e6, float(fallback["y"])))
            fz = max(-bed_z, min(z_cap, float(fallback["z"])))
        else:
            fx = bed_x / 2.0
            fy = bed_y / 2.0
            fz = max(0.0, min(z_cap, float(fallback["z"]))) if fallback else 0.0
        frames = [
            {
                "l": fallback["layer"] if fallback else 0,
                "x0": fx,
                "y0": fy,
                "z0": fz,
                "x1": fx,
                "y1": fy,
                "z1": fz,
                "t": 0.0,
                "tr": 0,
                "spd": 0.0,
                "flw": 0.0,
                "sev": fallback["severity"] if fallback else None,
                "code": fallback["code"] if fallback else None,
            }
        ]

    meta = {
        "title": str(title or ("PrintGuard Inspector: %s" % (name or "unnamed"))),
        "source": name,
        "verdict": verdict,
        "profile": profile_id,
        "layers": int(_finite(_field(sim, "layer_count", 0), 0)),
        "moves": int(_finite(_field(sim, "move_count", 0), 0)),
        "estimated": _finite(_field(sim, "estimated_time_s", 0.0), 0.0),
        "elapsed": _finite(_field(sim, "elapsed_s", 0.0), 0.0),
        "clearance": _finite(_field(sim, "min_clearance_mm", 0.0), 0.0),
        "maxZ": round(max_z, 3),
        "checkCounts": _sanitize_check_counts(_field(stats, "check_counts", {})),
        "mode": view_mode,
    }

    return {
        "meta": meta,
        "bed": {
            "x": round(bed_x, 3),
            "y": round(bed_y, 3),
            "z": round(bed_z, 3),
        },
        "usable": usable,
        "zones": zones,
        "frames": frames,
        "findings": findings,
        "grid": grid,
        "gridMax": grid_peak,
    }


_PAGE_3D = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PG_TITLE__</title>
<style>
  :root {
    --bg: #050811;
    --panel: #0c1324;
    --panel-2: #080e1c;
    --line: #1b2842;
    --line-2: #314467;
    --text: #e2e8f0;
    --dim: #94a3b8;
    --muted: #64748b;
    --accent: #22d3ee;
    --amber: #f59e0b;
    --red: #f43f5e;
    --green: #34d399;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Ubuntu,
                 "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .pg-shell {
    display: flex; flex-direction: column;
    height: 100vh; height: 100dvh; min-height: 480px; max-height: 1440px;
    padding: 8px 10px; gap: 8px;
  }
  .pg-head {
    display: flex; align-items: center; gap: 10px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 8px 12px; flex: 0 0 auto;
  }
  .pg-brand {
    display: flex; align-items: center; gap: 8px;
    font-weight: 800; letter-spacing: .12em; font-size: 12px;
    white-space: nowrap;
  }
  .pg-brand .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--accent); box-shadow: 0 0 12px var(--accent);
  }
  .pg-brand .sub {
    color: var(--accent); font-weight: 700; letter-spacing: .06em;
    font-size: 11px; opacity: .9;
  }
  .pg-file {
    flex: 1 1 auto; min-width: 0; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap;
    color: var(--dim); font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .pg-meta { color: var(--muted); font-size: 11px; white-space: nowrap; }
  .pg-rbadge {
    flex: 0 0 auto; font-size: 10px; font-weight: 700; letter-spacing: .08em;
    padding: 4px 9px; border-radius: 999px;
    background: rgba(34,211,238,.10); color: #67e8f9;
    border: 1px solid rgba(34,211,238,.32);
    text-transform: uppercase;
  }
  .pg-rbadge.fallback {
    background: rgba(167,139,250,.14); color: #ddd6fe;
    border-color: rgba(167,139,250,.4);
  }
  .pg-verdict {
    flex: 0 0 auto; font-size: 12px; font-weight: 800; letter-spacing: .1em;
    padding: 4px 12px; border-radius: 999px;
    background: rgba(148,163,184,.12); color: var(--dim);
    border: 1px solid rgba(148,163,184,.25);
  }
  .pg-verdict.pass { color: var(--green); border-color: rgba(52,211,153,.45); background: rgba(52,211,153,.10); }
  .pg-verdict.warn { color: var(--amber); border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.10); }
  .pg-verdict.fail { color: var(--red); border-color: rgba(244,63,94,.5); background: rgba(244,63,94,.12); }

  .pg-main {
    flex: 1 1 auto; min-height: 0;
    display: grid; grid-template-columns: minmax(0, 1fr) 320px;
    grid-template-rows: minmax(0, 1fr); gap: 8px;
  }
  .pg-stage {
    position: relative; min-height: 280px;
    background:
      radial-gradient(105% 95% at 50% 12%, #13203b 0%, #091020 55%, #050811 100%);
    border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
    touch-action: none; user-select: none; cursor: grab;
  }
  .pg-stage.dragging { cursor: grabbing; }
  .pg-stage.turbo-glow {
    border-color: rgba(244,63,94,.78);
    box-shadow: 0 0 0 1px rgba(34,211,238,.35) inset,
                0 0 24px rgba(244,63,94,.22);
  }
  #gl3d, #bed {
    position: absolute; inset: 0; width: 100%; height: 100%; display: block;
  }
  #bed { pointer-events: none; }

  .cam-bar {
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
    pointer-events: none; z-index: 4;
  }
  .cam-group {
    display: inline-flex; flex-wrap: wrap; gap: 4px; padding: 4px;
    background: rgba(8,14,28,.78); backdrop-filter: blur(8px);
    border: 1px solid rgba(51,65,85,.65); border-radius: 999px;
    pointer-events: auto;
  }
  .cam-pill {
    font-size: 10.5px; font-weight: 700; letter-spacing: .03em;
    padding: 4px 10px; border-radius: 999px; border: 1px solid transparent;
    background: transparent; color: var(--dim); cursor: pointer;
  }
  .cam-pill:hover { color: var(--text); background: rgba(30,41,59,.7); }
  .cam-pill.active {
    background: rgba(34,211,238,.20); color: #a5f3fc;
    border-color: rgba(34,211,238,.55);
  }
  .cam-pill.spin-on {
    background: rgba(167,139,250,.22); color: #e9d5ff;
    border-color: rgba(167,139,250,.65);
  }
  .cam-hint {
    position: absolute; left: 12px; bottom: 10px; z-index: 4;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(8,14,28,.72); border: 1px solid rgba(30,41,59,.7);
    color: var(--muted); font-size: 10px; pointer-events: none;
  }

  .pg-side {
    display: flex; flex-direction: column; gap: 8px; min-height: 0;
    overflow-y: auto;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 8px 10px; min-height: 0;
  }
  .panel-title {
    font-size: 10px; letter-spacing: .14em; text-transform: uppercase;
    color: var(--muted); font-weight: 700; margin-bottom: 6px;
  }
  .hud {
    flex: 0 0 auto;
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 5px 7px;
  }
  .metric {
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 6px; min-width: 0; background: var(--panel-2); border-radius: 8px; padding: 5px 8px;
    border: 1px solid rgba(27,40,66,.7);
  }
  .metric b {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; font-weight: 700; color: #f1f5f9;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%;
  }
  .metric span {
    font-size: 9px; letter-spacing: .07em; color: var(--muted);
    text-transform: uppercase; white-space: nowrap;
  }
  .hud .metric.wide { grid-column: span 2; }
  .mood-happy { color: #67e8f9 !important; }
  .mood-zoom { color: #fde047 !important; }
  .mood-sweat { color: #fbbf24 !important; }
  .mood-spag { color: #fb923c !important; }
  .mood-bonk { color: #fb7185 !important; }
  .mood-win { color: #34d399 !important; }

  .tower { flex: 0 0 auto; height: 122px; display: flex; flex-direction: column; }
  .tower .canvas-wrap { position: relative; flex: 1 1 auto; min-height: 0; }
  #tower { position: absolute; inset: 0; width: 100%; height: 100%; }

  .logwrap { flex: 4 1 0; display: flex; flex-direction: column; min-height: 84px; }
  #log {
    flex: 1 1 auto; min-height: 0; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px; line-height: 1.42; display: flex; flex-direction: column; gap: 3px;
  }
  #log::-webkit-scrollbar, #findings::-webkit-scrollbar { width: 7px; }
  #log::-webkit-scrollbar-thumb, #findings::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 8px; }
  .log-row { display: flex; gap: 6px; align-items: flex-start; color: var(--dim); }
  .log-badge {
    flex: 0 0 auto; font-size: 8.5px; font-weight: 800; letter-spacing: .06em;
    padding: 1px 5px; border-radius: 4px; background: #1e293b; color: #94a3b8;
  }
  .log-row.warn .log-badge { background: rgba(245,158,11,.18); color: var(--amber); }
  .log-row.fail .log-badge { background: rgba(244,63,94,.22); color: #fb7185; }
  .log-row.tool .log-badge { background: rgba(167,139,250,.18); color: #c4b5fd; }
  .log-row.info .log-badge { background: rgba(34,211,238,.14); color: var(--accent); }

  .side-bar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 6px; padding: 0 2px; flex: 0 0 auto;
  }
  .side-bar .panel-title { margin-bottom: 0; white-space: nowrap; }
  .side-tabs { display: inline-flex; gap: 3px; }
  .side-tab {
    font-size: 9px; font-weight: 700; letter-spacing: .05em;
    padding: 2px 7px; border-radius: 999px;
    border: 1px solid var(--line); background: var(--panel); color: var(--muted);
    cursor: pointer; text-transform: uppercase;
  }
  .side-tab:hover { color: var(--text); border-color: var(--line-2); }
  .side-tab.active {
    background: rgba(34,211,238,.16); color: #a5f3fc;
    border-color: rgba(34,211,238,.5);
  }
  .pg-side.tab-findings .logwrap { display: none; }
  .pg-side.tab-findings .findwrap { flex: 1 1 auto; }
  .pg-side.tab-log .findwrap { display: none; }
  .pg-side.tab-log .logwrap { flex: 1 1 auto; }
  .findwrap { flex: 5 1 0; display: flex; flex-direction: column; min-height: 90px; }
  #findings { flex: 1 1 auto; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .card {
    border: 1px solid var(--line); border-left-width: 3px; border-radius: 8px;
    padding: 6px 8px; background: var(--panel-2); cursor: pointer;
    transition: transform .08s ease, border-color .12s ease;
  }
  .card:hover { transform: translateX(2px); border-color: var(--line-2); }
  .card .code { font-size: 11px; font-weight: 800; letter-spacing: .04em; }
  .card .where { font-size: 9.5px; color: var(--muted); margin-left: 6px; font-weight: 600; }
  .card .msg { font-size: 10.5px; color: var(--dim); margin-top: 2px; }
  .card .fix { font-size: 10px; color: var(--muted); margin-top: 2px; font-style: italic; }
  .card.fail { border-left-color: var(--red); }
  .card.fail .code { color: #fb7185; }
  .card.warn { border-left-color: var(--amber); }
  .card.warn .code { color: #fbbf24; }
  .card.swap { border-left-color: var(--violet); }
  .card.swap .code { color: #c4b5fd; }
  .card.info { border-left-color: var(--accent); }
  .card.info .code { color: var(--accent); }
  .card.active { box-shadow: 0 0 0 1px rgba(34,211,238,.6) inset; }
  .empty { color: #475569; font-size: 11px; padding: 4px; }

  .pg-controls {
    flex: 0 0 auto; display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 7px 10px;
  }
  .pg-controls.turbo-glow {
    border-color: rgba(244,63,94,.7);
    box-shadow: 0 0 18px rgba(244,63,94,.18);
  }
  button {
    font-family: inherit; font-size: 11px; font-weight: 700; letter-spacing: .04em;
    color: var(--text); background: #131c2e; border: 1px solid var(--line-2);
    border-radius: 8px; padding: 6px 10px; cursor: pointer;
    transition: background .12s ease, border-color .12s ease, transform .06s ease;
  }
  button:hover { background: #1b2740; border-color: #475569; }
  button:active { transform: scale(.97); }
  button.primary { background: rgba(34,211,238,.14); border-color: rgba(34,211,238,.55); color: #a5f3fc; }
  button.active-pill { background: rgba(34,211,238,.18); border-color: rgba(34,211,238,.65); color: #a5f3fc; }
  .pills, .seg-group { display: flex; gap: 4px; flex-wrap: wrap; align-items: center; }
  .pill { padding: 5px 9px; border-radius: 999px; font-size: 10.5px; }
  .pill.active { background: rgba(34,211,238,.20); border-color: rgba(34,211,238,.7); color: #a5f3fc; }
  .pill.crazy { border-color: rgba(244,63,94,.5); color: #fda4af; }
  .pill.crazy.active {
    background: linear-gradient(90deg, rgba(244,63,94,.32), rgba(245,158,11,.28), rgba(34,211,238,.3));
    border-color: rgba(244,63,94,.9); color: #fff1f2;
  }
  .sep { width: 1px; height: 20px; background: var(--line); margin: 0 2px; }
  .tog { display: flex; align-items: center; gap: 5px; font-size: 10.5px; color: var(--dim); cursor: pointer; user-select: none; }
  .tog input { accent-color: #22d3ee; width: 13px; height: 13px; cursor: pointer; }
  .scrub-wrap {
    flex: 0 0 auto; display: flex; align-items: center; gap: 10px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 6px 12px;
  }
  .scrub-wrap input[type=range] { flex: 1 1 auto; accent-color: #22d3ee; height: 18px; cursor: pointer; }
  .scrub-wrap .frame { font-family: ui-monospace, monospace; font-size: 10.5px; color: var(--dim); white-space: nowrap; }

  @media (max-height: 820px) and (min-width: 921px) {
    .pg-shell { padding: 6px 8px; gap: 6px; }
    .pg-head { padding: 6px 10px; }
    .pg-main { grid-template-columns: minmax(0, 1fr) 320px; gap: 6px; }
    .pg-side { gap: 6px; }
    .panel { padding: 6px 8px; }
    .hud { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px 5px; }
    .hud .metric {
      flex-direction: column; align-items: flex-start; justify-content: center;
      gap: 1px; padding: 3px 6px;
    }
    .hud .metric b { font-size: 11.5px; }
    .hud .metric span { font-size: 8px; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
    .hud .metric.wide { grid-column: span 1; }
    .tower { height: 78px; }
    .pg-controls { padding: 5px 8px; gap: 5px; }
    button { padding: 4px 8px; font-size: 10.5px; }
    .pill { padding: 4px 8px; font-size: 10px; }
    .scrub-wrap { padding: 4px 10px; }
  }

  @media (max-width: 920px) {
    .pg-shell { height: auto; min-height: 100vh; max-height: none; padding: 6px; gap: 6px; }
    .pg-head { order: 1; padding: 6px 10px; flex-wrap: wrap; gap: 5px 8px; }
    .pg-brand { margin-right: auto; }
    .pg-head .pg-file { order: 4; flex: 1 1 100%; }
    .pg-main { display: contents; }
    .pg-stage { order: 2; height: 390px; min-height: 310px; flex: 0 0 auto; }
    .scrub-wrap { order: 3; padding: 5px 10px; }
    .pg-controls { order: 4; padding: 6px 8px; gap: 5px; }
    .pg-side { order: 5; flex-direction: row; flex-wrap: wrap; overflow-y: visible; }
    .side-bar { flex: 1 1 100%; }
    .pg-side .panel { flex: 1 1 240px; min-width: 0; }
    .logwrap, .findwrap { max-height: 190px; min-height: 110px; }
    .pg-head .pg-meta { display: none; }
    .cam-hint {
      left: 8px; bottom: 8px; padding: 3px 8px; font-size: 9.5px;
      max-width: calc(100% - 16px); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
  }
</style>
</head>
<body>
<div class="pg-shell">
  <header class="pg-head">
    <div class="pg-brand"><span class="dot"></span>PRINTGUARD<span class="sub">Nozzy 3D Cinema</span></div>
    <div class="pg-file" title="__PG_SOURCE__">__PG_SOURCE__</div>
    <div class="pg-meta">__PG_META__</div>
    <div class="pg-rbadge" id="rendererBadge">WebGL</div>
    <div class="pg-verdict __PG_VCLASS__">__PG_VERDICT__</div>
  </header>

  <main class="pg-main">
    <section class="pg-stage" id="stage">
      <canvas id="gl3d"></canvas>
      <canvas id="bed"></canvas>
      <div class="cam-bar">
        <div class="cam-group" id="camPills">
          <button class="cam-pill active" data-cam="orbit">3D Orbit</button>
          <button class="cam-pill" data-cam="follow">Follow Nozzy</button>
          <button class="cam-pill" data-cam="nozzle">Nozzle Cam</button>
          <button class="cam-pill" data-cam="side">Gantry Side</button>
          <button class="cam-pill" data-cam="top">2D Top</button>
        </div>
        <div class="cam-group">
          <button class="cam-pill" id="turntableBtn">Turntable</button>
          <button class="cam-pill" id="resetCamBtn">Reset View</button>
        </div>
      </div>
      <div class="cam-hint">Drag: Orbit &bull; Shift/Right-Drag: Pan &bull; Wheel: Zoom &bull; Dbl-Click: Reset &bull; Space: Play &bull; N: Crash</div>
    </section>

    <aside class="pg-side">
      <div class="panel hud" id="hud">
        <div class="metric"><b id="hudLayer">0</b><span>Layer</span></div>
        <div class="metric"><b id="hudClear">0</b><span>Min clear mm</span></div>
        <div class="metric"><b id="hudX">0.0</b><span>X mm</span></div>
        <div class="metric"><b id="hudY">0.0</b><span>Y mm</span></div>
        <div class="metric"><b id="hudZ">0.00</b><span>Z mm</span></div>
        <div class="metric"><b id="hudSpeed">0</b><span>Speed mm/s</span></div>
        <div class="metric"><b id="hudFlow">0.00</b><span>Flow mm3/s</span></div>
        <div class="metric"><b id="hudEst">0s</b><span>Est time</span></div>
        <div class="metric wide"><b id="hudMood" class="mood-happy">HAPPY ^_^</b><span>Nozzy Mood</span></div>
      </div>
      <div class="panel tower">
        <div class="panel-title">Z Tower</div>
        <div class="canvas-wrap"><canvas id="tower"></canvas></div>
      </div>
      <div class="side-bar">
        <span class="panel-title">Telemetry &amp; Crashes</span>
        <div class="side-tabs" id="sideTabs">
          <button class="side-tab active" data-stab="split">Split</button>
          <button class="side-tab" data-stab="findings">Findings</button>
          <button class="side-tab" data-stab="log">Log</button>
        </div>
      </div>
      <div class="panel logwrap">
        <div class="panel-title">Comic Event Log</div>
        <div id="log"></div>
      </div>
      <div class="panel findwrap">
        <div class="panel-title">Findings <span id="fcount"></span></div>
        <div id="findings"></div>
      </div>
    </aside>
  </main>

  <footer class="pg-controls" id="ctrlBar">
    <button id="playBtn" class="primary">Pause</button>
    <div class="pills" id="pills">
      <button class="pill" data-mult="1">1x</button>
      <button class="pill" data-mult="5">5x</button>
      <button class="pill active" data-mult="25">25x</button>
      <button class="pill" data-mult="100">100x</button>
      <button class="pill crazy" data-mult="500">GO CRAZY 500x</button>
    </div>
    <button id="jumpBtn">Jump to Next Crash</button>
    <button id="replayBtn">Replay Crash</button>
    <span class="sep"></span>
    <div class="seg-group" id="colorPills">
      <button class="pill active" data-cmode="0">AMS Color</button>
      <button class="pill" data-cmode="1">Height Z</button>
      <button class="pill" data-cmode="2">Speed / Risk</button>
    </div>
    <button class="pill" id="ghostBtn">Ghost Mesh</button>
    <label class="tog"><input type="checkbox" id="travelsTog" checked><span>Travels</span></label>
    <label class="tog"><input type="checkbox" id="zonesTog" checked><span>Zones</span></label>
    <label class="tog"><input type="checkbox" id="autoSlow" checked><span>Auto-slow</span></label>
    <button class="pill" id="sfxBtn">SFX: Off</button>
  </footer>

  <div class="scrub-wrap">
    <span class="frame" id="frameLabel">frame 0 / 0</span>
    <input id="scrub" type="range" min="0" max="0" value="0" step="1" aria-label="Frame scrubber">
    <span class="frame" id="timeLabel">0.0s</span>
  </div>
</div>

<script id="pg-data" type="application/json">__PG_DATA__</script>
<script>
(function () {
  'use strict';

  var DATA = JSON.parse(document.getElementById('pg-data').textContent, function (key, val) {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') return undefined;
    return val;
  });
  var MAX_FRAMES_JS = 20000;
  var RAW_FR = Array.isArray(DATA.frames) ? DATA.frames : [];
  var FR = (function (arr) {
    if (arr.length <= MAX_FRAMES_JS) return arr;
    var crit = [], norm = [];
    for (var i = 0; i < arr.length; i++) {
      var s = arr[i] && arr[i].sev ? String(arr[i].sev).toUpperCase() : '';
      if (s === 'FAIL' || s === 'WARN' || s === 'SWAP') crit.push(i);
      else norm.push(i);
    }
    var picked = [];
    if (crit.length >= MAX_FRAMES_JS) {
      for (var ci = 0; ci < MAX_FRAMES_JS; ci++) {
        picked.push(crit[Math.round(ci * (crit.length - 1) / (MAX_FRAMES_JS - 1))]);
      }
    } else {
      picked = crit.slice();
      var rem = MAX_FRAMES_JS - picked.length;
      if (rem > 0 && norm.length) {
        if (norm.length <= rem) {
          for (var ni = 0; ni < norm.length; ni++) picked.push(norm[ni]);
        } else if (rem === 1) {
          picked.push(norm[0]);
        } else {
          for (var nj = 0; nj < rem; nj++) {
            picked.push(norm[Math.round(nj * (norm.length - 1) / (rem - 1))]);
          }
        }
      }
      picked.sort(function (a, b) { return a - b; });
    }
    var out = [];
    for (var pi = 0; pi < picked.length; pi++) out.push(arr[picked[pi]]);
    return out;
  })(RAW_FR);
  var N = FR.length;
  var RAW_BED = DATA.bed || {};
  var BED = {
    x: clamp(posFinite(RAW_BED.x, 256), 1, 2000),
    y: clamp(posFinite(RAW_BED.y, 256), 1, 2000),
    z: clamp(posFinite(RAW_BED.z, 256), 1, 2000)
  };
  var BED_MAX_DIM = Math.max(BED.x, BED.y);
  var BED_GRID_STEP = (BED_MAX_DIM <= 1500) ? 10 : Math.max(10, Math.ceil(BED_MAX_DIM / 150 / 10) * 10);
  var USABLE = (Array.isArray(DATA.usable) && DATA.usable.length >= 4)
    ? [num(DATA.usable[0], 0), num(DATA.usable[1], 0),
       num(DATA.usable[2], BED.x), num(DATA.usable[3], BED.y)]
    : [0, 0, BED.x, BED.y];
  var META = DATA.meta || {};
  var ZONES = sanitizeZones(DATA.zones);
  var GRID = Array.isArray(DATA.grid) ? DATA.grid : [];
  var GRID_MAX = Math.max(0, num(DATA.gridMax, 0));
  var FIND = Array.isArray(DATA.findings) ? DATA.findings : [];

  var REDUCED_MOTION = false;
  if (window.matchMedia) {
    try {
      REDUCED_MOTION = !!window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    } catch (err) {
      REDUCED_MOTION = false;
    }
  }

  var TOOL_RGB = [
    [0.13, 0.83, 0.93],
    [0.98, 0.75, 0.14],
    [0.20, 0.83, 0.60],
    [0.98, 0.44, 0.52],
    [0.65, 0.55, 0.98],
    [0.96, 0.45, 0.71]
  ];
  var TOOL_HEX = ['#22d3ee', '#fbbf24', '#34d399', '#fb7185', '#a78bfa', '#f472b6'];
  var RAMP = [
    [0.00, [68, 1, 84]],
    [0.22, [59, 82, 139]],
    [0.45, [33, 145, 140]],
    [0.68, [94, 201, 98]],
    [0.85, [233, 213, 60]],
    [1.00, [255, 146, 43]]
  ];

  // -- numeric & bounds helpers ------------------------------------------
  function num(v, fallback) {
    var n = Number(v);
    return Number.isFinite(n) ? n : (fallback === undefined ? 0 : fallback);
  }
  function posFinite(v, fallback) {
    var n = num(v, fallback);
    return n > 0 ? n : fallback;
  }
  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function sanitizeZones(raw) {
    var list = Array.isArray(raw) && raw.length ? raw.slice(0, 16) : [
      { name: 'nozzle_tip_cone', z_min_mm: 0, z_max_mm: 2.4, dx_neg_mm: 3, dx_pos_mm: 3, dy_neg_mm: 3, dy_pos_mm: 3 },
      { name: 'silicone_sock', z_min_mm: 2.4, z_max_mm: 4.5, dx_neg_mm: 8.5, dx_pos_mm: 8.5, dy_neg_mm: 11.5, dy_pos_mm: 10.5 },
      { name: 'duct_shroud', z_min_mm: 4.5, z_max_mm: 25, dx_neg_mm: 24, dx_pos_mm: 24, dy_neg_mm: 34, dy_pos_mm: 43 },
      { name: 'x_gantry', z_min_mm: 25, z_max_mm: BED.z, dx_neg_mm: BED.x, dx_pos_mm: BED.x, dy_neg_mm: 16, dy_pos_mm: 16 }
    ];
    var out = [];
    for (var i = 0; i < list.length; i++) {
      var z = list[i] || {};
      var z0 = clamp(num(z.z_min_mm, 0), 0, 2000);
      var z1 = Math.max(z0 + 0.2, clamp(num(z.z_max_mm, BED.z), z0 + 0.2, 2000));
      out.push({
        name: String(z.name || ('zone_' + i)),
        z_min_mm: z0,
        z_max_mm: z1,
        dx_neg_mm: clamp(num(z.dx_neg_mm, 24), 0.2, 2000),
        dx_pos_mm: clamp(num(z.dx_pos_mm, 24), 0.2, 2000),
        dy_neg_mm: clamp(num(z.dy_neg_mm, 24), 0.2, 2000),
        dy_pos_mm: clamp(num(z.dy_pos_mm, 24), 0.2, 2000)
      });
    }
    return out;
  }

  var VIS_PAD_X = BED.x * 0.16;
  var VIS_PAD_Y = BED.y * 0.16;
  var VIS_MIN_X = -VIS_PAD_X, VIS_MAX_X = BED.x + VIS_PAD_X;
  var VIS_MIN_Y = -VIS_PAD_Y, VIS_MAX_Y = BED.y + VIS_PAD_Y;
  var VIS_MIN_Z = -6.0, VIS_MAX_Z = BED.z * 1.08;

  function clampVisPoint(x, y, z) {
    return [
      clamp(num(x, BED.x * 0.5), VIS_MIN_X, VIS_MAX_X),
      clamp(num(y, BED.y * 0.5), VIS_MIN_Y, VIS_MAX_Y),
      clamp(num(z, 0), VIS_MIN_Z, VIS_MAX_Z)
    ];
  }

  function clipSegmentToVisBox(x0, y0, z0, x1, y1, z1) {
    var ax0 = num(x0, 0), ay0 = num(y0, 0), az0 = num(z0, 0);
    var ax1 = num(x1, 0), ay1 = num(y1, 0), az1 = num(z1, 0);
    if ((ax0 < VIS_MIN_X && ax1 < VIS_MIN_X) || (ax0 > VIS_MAX_X && ax1 > VIS_MAX_X) ||
        (ay0 < VIS_MIN_Y && ay1 < VIS_MIN_Y) || (ay0 > VIS_MAX_Y && ay1 > VIS_MAX_Y) ||
        (az0 < VIS_MIN_Z && az1 < VIS_MIN_Z) || (az0 > VIS_MAX_Z && az1 > VIS_MAX_Z)) {
      return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
    }
    var FAR_LIM = 1e6;
    var aFar = Math.max(Math.abs(ax0), Math.abs(ay0), Math.abs(az0)) > FAR_LIM;
    var bFar = Math.max(Math.abs(ax1), Math.abs(ay1), Math.abs(az1)) > FAR_LIM;
    if (aFar || bFar) {
      var hx = ax1 * 0.5 - ax0 * 0.5;
      var hy = ay1 * 0.5 - ay0 * 0.5;
      var hz = az1 * 0.5 - az0 * 0.5;
      var hm = Math.max(Math.abs(hx), Math.abs(hy), Math.abs(hz));
      if (!Number.isFinite(hm) || hm <= 0) {
        return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
      }
      var ux = hx / hm, uy = hy / hm, uz = hz / hm;
      if (!aFar && bFar) {
        ax1 = ax0 + ux * FAR_LIM; ay1 = ay0 + uy * FAR_LIM; az1 = az0 + uz * FAR_LIM;
      } else if (aFar && !bFar) {
        ax0 = ax1 - ux * FAR_LIM; ay0 = ay1 - uy * FAR_LIM; az0 = az1 - uz * FAR_LIM;
      } else {
        ax0 = clamp(ax0, -FAR_LIM, FAR_LIM);
        ay0 = clamp(ay0, -FAR_LIM, FAR_LIM);
        az0 = clamp(az0, -FAR_LIM, FAR_LIM);
        ax1 = ax0 + ux * (2 * FAR_LIM);
        ay1 = ay0 + uy * (2 * FAR_LIM);
        az1 = az0 + uz * (2 * FAR_LIM);
      }
    }
    var dx = ax1 - ax0, dy = ay1 - ay0, dz = az1 - az0;
    if (!Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dz)) {
      return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
    }
    var t0 = 0.0, t1 = 1.0;
    var p = [-dx, dx, -dy, dy, -dz, dz];
    var q = [
      ax0 - VIS_MIN_X, VIS_MAX_X - ax0,
      ay0 - VIS_MIN_Y, VIS_MAX_Y - ay0,
      az0 - VIS_MIN_Z, VIS_MAX_Z - az0
    ];
    for (var i = 0; i < 6; i++) {
      if (Math.abs(p[i]) < 1e-9) {
        if (q[i] < 0) return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
      } else {
        var r = q[i] / p[i];
        if (!Number.isFinite(r)) return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
        if (p[i] < 0) {
          if (r > t1) return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
          if (r > t0) t0 = r;
        } else {
          if (r < t0) return [clampVisPoint(ax0, ay0, az0), clampVisPoint(ax1, ay1, az1)];
          if (r < t1) t1 = r;
        }
      }
    }
    return [
      clampVisPoint(ax0 + t0 * dx, ay0 + t0 * dy, az0 + t0 * dz),
      clampVisPoint(ax0 + t1 * dx, ay0 + t1 * dy, az0 + t1 * dz)
    ];
  }

  function isPointOOB(x, y, z) {
    var nx = num(x, 0), ny = num(y, 0), nz = num(z, 0);
    return nx < -5 || nx > BED.x + 5 || ny < -5 || ny > BED.y + 5 || nz < -0.5 || nz > BED.z + 5;
  }

  function rampRGB01(t) {
    t = clamp(t, 0, 1);
    var i = 0;
    while (i < RAMP.length - 2 && t > RAMP[i + 1][0]) i++;
    var a = RAMP[i], b = RAMP[i + 1];
    var span = (b[0] - a[0]) || 1;
    var f = (t - a[0]) / span;
    return [
      lerp(a[1][0], b[1][0], f) / 255,
      lerp(a[1][1], b[1][1], f) / 255,
      lerp(a[1][2], b[1][2], f) / 255
    ];
  }

  function speedRiskRGB01(spdNorm, riskCode) {
    if (riskCode >= 1.5) return [0.97, 0.25, 0.37];
    if (riskCode >= 0.5) return [0.98, 0.72, 0.14];
    var t = clamp(spdNorm, 0, 1);
    if (t < 0.35) {
      var f1 = t / 0.35;
      return [lerp(0.14, 0.20, f1), lerp(0.75, 0.86, f1), lerp(0.95, 0.62, f1)];
    }
    if (t < 0.72) {
      var f2 = (t - 0.35) / 0.37;
      return [lerp(0.20, 0.98, f2), lerp(0.86, 0.76, f2), lerp(0.62, 0.16, f2)];
    }
    var f3 = (t - 0.72) / 0.28;
    return [lerp(0.98, 0.96, f3), lerp(0.76, 0.32, f3), lerp(0.16, 0.28, f3)];
  }

  function frameColorRGB(f, modeInt) {
    var risk = f.sev === 'FAIL' ? 2 : ((f.sev === 'WARN' || f.sev === 'SWAP') ? 1 : 0);
    if (modeInt === 1) {
      var zn = clamp(num(f.z1, 0) / Math.max(1, PART.maxZ || 1), 0, 1);
      return risk >= 2 ? [0.98, 0.30, 0.42] : rampRGB01(zn);
    }
    if (modeInt === 2) {
      var sn = clamp(num(f.spd, 0) / Math.max(80, PART.maxSpeed || 220), 0, 1);
      return speedRiskRGB01(sn, risk);
    }
    var tr = Math.abs(f.tr | 0) % TOOL_RGB.length;
    var base = TOOL_RGB[tr];
    if (risk >= 2) return [0.98, 0.28, 0.38];
    if (risk === 1) return [lerp(base[0], 0.98, 0.6), lerp(base[1], 0.75, 0.6), lerp(base[2], 0.14, 0.6)];
    return base;
  }

  // -- model summary & bounds --------------------------------------------
  var PART = (function () {
    var x0 = BED.x, y0 = BED.y, x1 = 0, y1 = 0, mz = 0, mSpd = 0, count = 0;
    for (var i = 0; i < N; i++) {
      var f = FR[i];
      if (f.spd > mSpd && f.spd < 2000) mSpd = f.spd;
      if (!isPointOOB(f.x1, f.y1, f.z1) && f.flw > 0) {
        if (f.x1 < x0) x0 = f.x1;
        if (f.x1 > x1) x1 = f.x1;
        if (f.y1 < y0) y0 = f.y1;
        if (f.y1 > y1) y1 = f.y1;
        if (f.z1 > mz) mz = f.z1;
        count++;
      }
    }
    if (count === 0) {
      x0 = USABLE[0]; y0 = USABLE[1]; x1 = USABLE[2]; y1 = USABLE[3];
      mz = Math.max(0, clamp(num(META.maxZ, 0), 0, BED.z));
    }
    var cx = (x0 + x1) * 0.5;
    var cy = (y0 + y1) * 0.5;
    var span = Math.max(Math.hypot(x1 - x0, y1 - y0), mz * 1.4, Math.max(BED.x, BED.y) * 0.58);
    return {
      cx: cx, cy: cy, maxZ: Math.max(mz, num(META.maxZ, 0), 1),
      span: span, maxSpeed: Math.max(80, mSpd)
    };
  })();

  var GANTRY_Z_MIN = (function () {
    for (var i = 0; i < ZONES.length; i++) {
      if (ZONES[i].name.indexOf('gantry') >= 0) return ZONES[i].z_min_mm;
    }
    return 25.0;
  })();

  var CARRIAGE_SPEC = (function () {
    var frontY = 20.6, backY = 24.0, faceDz = 13.0;
    for (var i = 0; i < ZONES.length; i++) {
      var z = ZONES[i];
      var nm = z.name.toLowerCase();
      if (nm.indexOf('nozzle') < 0 && nm.indexOf('sock') < 0 && nm.indexOf('gantry') < 0) {
        frontY = Math.min(20.6, z.dy_neg_mm * 0.60) + 0.8;
        backY = Math.min(24.0, z.dy_pos_mm * 0.56) + 0.8;
        faceDz = z.z_min_mm + Math.max(6.0, (z.z_max_mm - z.z_min_mm) * 0.48);
        break;
      }
    }
    return { frontY: frontY, backY: backY, faceDz: faceDz };
  })();

  // -- DOM refs ----------------------------------------------------------
  var stage = document.getElementById('stage');
  var sidePanel = document.querySelector('.pg-side');
  var glCv = document.getElementById('gl3d');
  var bedCv = document.getElementById('bed');
  var bedCtx = bedCv.getContext('2d');
  var towerCv = document.getElementById('tower');
  var towerCtx = towerCv.getContext('2d');
  var ctrlBar = document.getElementById('ctrlBar');
  var rendererBadge = document.getElementById('rendererBadge');
  var logEl = document.getElementById('log');
  var findEl = document.getElementById('findings');
  var scrub = document.getElementById('scrub');
  var frameLabel = document.getElementById('frameLabel');
  var timeLabel = document.getElementById('timeLabel');
  var playBtn = document.getElementById('playBtn');
  var hudLayer = document.getElementById('hudLayer');
  var hudClear = document.getElementById('hudClear');
  var hudX = document.getElementById('hudX');
  var hudY = document.getElementById('hudY');
  var hudZ = document.getElementById('hudZ');
  var hudSpeed = document.getElementById('hudSpeed');
  var hudFlow = document.getElementById('hudFlow');
  var hudEst = document.getElementById('hudEst');
  var hudMood = document.getElementById('hudMood');
  var ghostBtn = document.getElementById('ghostBtn');
  var turntableBtn = document.getElementById('turntableBtn');
  var sfxBtn = document.getElementById('sfxBtn');

  // -- playback & simulation state ---------------------------------------
  var idx = 0, acc = 0, playing = N > 1, mult = 25;
  var autoslow = true, showZones = true, showTravels = true, showGhost = false;
  var colorMode = 0; // 0=AMS, 1=Height Z, 2=Speed/Risk
  var sfxEnabled = false;
  var slowUntil = 0, shakeUntil = 0, failUntil = 0, warnUntil = 0, bonkCode = null;
  var gantryCrashUntil = 0, toolheadCrashUntil = 0, replayTarget = -1;
  var crashRing = null;
  var bubble = null, lastFailIdx = -1, lastWarnCode = null, lastBubbleEmit = 0, lastSfxEmit = 0;
  var lastSparkEmit = 0, victoryFired = false;
  var sparks = [], noodles = [], confetti = [];
  var lastTs = 0, hudTick = 0, STAGE_HIDDEN = false;

  var CUR = {
    x: FR[0] ? FR[0].x1 : BED.x * 0.5,
    y: FR[0] ? FR[0].y1 : BED.y * 0.5,
    z: FR[0] ? FR[0].z1 : 0,
    rawX: FR[0] ? FR[0].x1 : BED.x * 0.5,
    rawY: FR[0] ? FR[0].y1 : BED.y * 0.5,
    rawZ: FR[0] ? FR[0].z1 : 0,
    l: FR[0] ? FR[0].l : 0,
    t: FR[0] ? FR[0].t : 0,
    spd: 0, flw: 0, tr: 0, sev: null, code: null, oob: false
  };
  var SPRING = { tiltX: 0, tiltY: 0, recoilZ: 0, velZ: 0, vx: 0, vy: 0 };

  // -- 3D camera state ---------------------------------------------------
  var W = 640, H = 560, PX_W = 640, PX_H = 560;
  var EFF_DPR_X = 1, EFF_DPR_Y = 1;
  var BASE_DIST = Math.max(BED.x, BED.y) * 1.48;
  var CAM = {
    yaw: -0.86,
    pitch: 0.62,
    zoom: 1.0,
    fovDeg: 40,
    tx: PART.cx,
    ty: PART.cy,
    tz: Math.min(BED.z * 0.4, PART.maxZ * 0.45),
    ex: PART.cx,
    ey: PART.cy - 200,
    ez: 160,
    preset: (String(META.mode || '3d').toLowerCase() === '2d') ? 'top' : 'orbit',
    turntable: false,
    goal: null
  };
  var MVP = new Float32Array(16);
  var VIEW_MAT = new Float32Array(16);
  var PROJ_MAT = new Float32Array(16);

  function setCamPreset(preset, immediate) {
    CAM.preset = preset;
    document.querySelectorAll('#camPills .cam-pill').forEach(function (btn) {
      btn.classList.toggle('active', btn.dataset.cam === preset);
    });
    var goal = {
      yaw: CAM.yaw, pitch: CAM.pitch, zoom: CAM.zoom, fovDeg: 40,
      tx: PART.cx, ty: PART.cy, tz: Math.min(BED.z * 0.4, PART.maxZ * 0.45)
    };
    if (preset === 'orbit') {
      goal.yaw = -0.86;
      goal.pitch = 0.62;
      goal.zoom = clamp(Math.max(BED.x, BED.y) / Math.max(120, PART.span * 1.05), 0.72, 1.45);
      goal.fovDeg = 40;
    } else if (preset === 'follow') {
      goal.yaw = -0.82;
      goal.pitch = 0.50;
      goal.zoom = 1.85;
      goal.fovDeg = 42;
      goal.tx = CUR.x; goal.ty = CUR.y; goal.tz = CUR.z + 8;
    } else if (preset === 'nozzle') {
      goal.yaw = -1.12;
      goal.pitch = 0.16;
      goal.zoom = 3.6;
      goal.fovDeg = 44;
      goal.tx = CUR.x; goal.ty = CUR.y; goal.tz = CUR.z + 6;
    } else if (preset === 'side') {
      goal.yaw = -Math.PI * 0.5;
      goal.pitch = 0.10;
      goal.zoom = 1.25;
      goal.fovDeg = 38;
      goal.tx = BED.x * 0.5; goal.ty = BED.y * 0.5; goal.tz = Math.max(10, PART.maxZ * 0.45);
    } else if (preset === 'top') {
      goal.yaw = -Math.PI * 0.5;
      goal.pitch = 1.54;
      goal.zoom = 0.96;
      goal.fovDeg = 5.0;
      goal.tx = BED.x * 0.5; goal.ty = BED.y * 0.5; goal.tz = 0;
    }
    if (immediate || REDUCED_MOTION) {
      CAM.yaw = goal.yaw; CAM.pitch = goal.pitch; CAM.zoom = goal.zoom;
      CAM.fovDeg = goal.fovDeg; CAM.tx = goal.tx; CAM.ty = goal.ty; CAM.tz = goal.tz;
      CAM.goal = null;
    } else {
      CAM.goal = goal;
    }
  }

  function flyCameraTo(x, y, z) {
    var pt = clampVisPoint(x, y, z);
    if (CAM.preset === 'top') {
      CAM.goal = {
        yaw: -Math.PI * 0.5, pitch: 1.54, zoom: Math.max(CAM.zoom, 1.8), fovDeg: 5.0,
        tx: pt[0], ty: pt[1], tz: 0
      };
    } else {
      CAM.goal = {
        yaw: CAM.yaw, pitch: clamp(CAM.pitch, 0.24, 0.95), zoom: clamp(Math.max(CAM.zoom, 2.0), 1.4, 3.6),
        fovDeg: 40, tx: pt[0], ty: pt[1], tz: clamp(pt[2], 0, BED.z)
      };
    }
  }

  // -- 4x4 matrix math (column-major) ------------------------------------
  function mat4Multiply(out, a, b) {
    for (var col = 0; col < 4; col++) {
      var b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8] * b2  + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2  + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
  }

  function mat4Perspective(out, fovyRad, aspect, near, far) {
    var f = 1.0 / Math.tan(fovyRad * 0.5);
    var nf = 1.0 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1.0;
    out[14] = 2.0 * far * near * nf;
  }

  function mat4LookAt(out, ex, ey, ez, tx, ty, tz) {
    var zx = ex - tx, zy = ey - ty, zz = ez - tz;
    var zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;
    // world up = (0, 0, 1)
    var xx = -zy, xy = zx, xz = 0; // cross((0,0,1), z) = (-z.y, z.x, 0)
    var xl = Math.hypot(xx, xy, xz);
    if (xl < 1e-6) { xx = 1; xy = 0; xz = 0; }
    else { xx /= xl; xy /= xl; xz /= xl; }
    var yx = zy * xz - zz * xy;
    var yy = zz * xx - zx * xz;
    var yz = zx * xy - zy * xx;
    out[0] = xx; out[4] = xy; out[8]  = xz; out[12] = -(xx * ex + xy * ey + xz * ez);
    out[1] = yx; out[5] = yy; out[9]  = yz; out[13] = -(yx * ex + yy * ey + yz * ez);
    out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * ex + zy * ey + zz * ez);
    out[3] = 0;  out[7] = 0;  out[11] = 0;  out[15] = 1;
  }

  function updateCameraMatrices(dt, now) {
    if (CAM.goal) {
      var rate = Math.min(1, dt * 8.5);
      var g = CAM.goal;
      CAM.yaw = lerp(CAM.yaw, g.yaw, rate);
      CAM.pitch = clamp(lerp(CAM.pitch, g.pitch, rate), 0.06, 1.54);
      CAM.zoom = clamp(lerp(CAM.zoom, g.zoom, rate), 0.25, 8.0);
      CAM.fovDeg = lerp(CAM.fovDeg, g.fovDeg, rate);
      CAM.tx = lerp(CAM.tx, g.tx, rate);
      CAM.ty = lerp(CAM.ty, g.ty, rate);
      CAM.tz = lerp(CAM.tz, g.tz, rate);
      if (CAM.preset === 'follow' || CAM.preset === 'nozzle') {
        g.tx = CUR.x;
        g.ty = CUR.y;
        g.tz = CUR.z + (CAM.preset === 'nozzle' ? 6.0 : 8.0);
      }
      if (Math.abs(CAM.yaw - g.yaw) + Math.abs(CAM.pitch - g.pitch) +
          Math.abs(CAM.zoom - g.zoom) + Math.abs(CAM.tx - g.tx) < 0.01) {
        CAM.goal = null;
      }
    }
    if (CAM.preset === 'follow' || CAM.preset === 'nozzle') {
      var followRate = Math.min(1, dt * 10);
      CAM.tx = lerp(CAM.tx, CUR.x, followRate);
      CAM.ty = lerp(CAM.ty, CUR.y, followRate);
      CAM.tz = lerp(CAM.tz, CUR.z + (CAM.preset === 'nozzle' ? 6.0 : 8.0), followRate);
    }
    if (CAM.turntable && !REDUCED_MOTION && CAM.preset !== 'top') {
      CAM.yaw += dt * 0.28;
    }

    var fovRad = clamp(CAM.fovDeg, 3.5, 65) * Math.PI / 180;
    var refScale = Math.tan(20 * Math.PI / 180) / Math.tan(fovRad * 0.5);
    var dist = clamp((BASE_DIST / clamp(CAM.zoom, 0.25, 8.0)) * refScale, 12, 24000);
    var cp = Math.cos(CAM.pitch), sp = Math.sin(CAM.pitch);
    var cy = Math.cos(CAM.yaw), sy = Math.sin(CAM.yaw);
    var sx = 0, syk = 0, sz = 0;
    if (!REDUCED_MOTION && now < shakeUntil) {
      var amp = 3.2 * ((shakeUntil - now) / 420);
      sx = (Math.random() * 2 - 1) * amp;
      syk = (Math.random() * 2 - 1) * amp;
      sz = (Math.random() * 2 - 1) * amp * 0.7;
    }
    var tx = CAM.tx + sx, ty = CAM.ty + syk, tz = CAM.tz + sz;
    var ex = tx + dist * cp * cy;
    var ey = ty + dist * cp * sy;
    var ez = tz + dist * sp;
    CAM.ex = ex; CAM.ey = ey; CAM.ez = ez;
    var aspect = Math.max(0.2, W / Math.max(1, H));
    var near = Math.max(1.5, dist * 0.08);
    var far = Math.max(near + 1200, dist * 3.2);
    mat4Perspective(PROJ_MAT, fovRad, aspect, near, far);
    mat4LookAt(VIEW_MAT, ex, ey, ez, tx, ty, tz);
    mat4Multiply(MVP, PROJ_MAT, VIEW_MAT);
  }

  var NEAR_W = 0.05;
  function transformClip(x, y, z) {
    return {
      cx: MVP[0] * x + MVP[4] * y + MVP[8]  * z + MVP[12],
      cy: MVP[1] * x + MVP[5] * y + MVP[9]  * z + MVP[13],
      cz: MVP[2] * x + MVP[6] * y + MVP[10] * z + MVP[14],
      cw: MVP[3] * x + MVP[7] * y + MVP[11] * z + MVP[15]
    };
  }
  function finishClipVert(v) {
    if (!Number.isFinite(v.cw) || v.cw <= 1e-6) return null;
    var invW = 1.0 / v.cw;
    var ndcX = v.cx * invW, ndcY = v.cy * invW, ndcZ = v.cz * invW;
    if (!Number.isFinite(ndcX) || !Number.isFinite(ndcY) || !Number.isFinite(ndcZ)) return null;
    return {
      sx: (ndcX * 0.5 + 0.5) * W,
      sy: (0.5 - ndcY * 0.5) * H,
      ndcZ: ndcZ,
      w: v.cw
    };
  }
  function clipSegNear(x0, y0, z0, x1, y1, z1) {
    var a = transformClip(x0, y0, z0);
    var b = transformClip(x1, y1, z1);
    if (!Number.isFinite(a.cw) || !Number.isFinite(b.cw)) return null;
    var aIn = a.cw >= NEAR_W, bIn = b.cw >= NEAR_W;
    if (!aIn && !bIn) return null;
    if (!aIn) {
      var ta = (NEAR_W - a.cw) / (b.cw - a.cw);
      a = { cx: lerp(a.cx, b.cx, ta), cy: lerp(a.cy, b.cy, ta), cz: lerp(a.cz, b.cz, ta), cw: NEAR_W };
    } else if (!bIn) {
      var tb = (NEAR_W - b.cw) / (a.cw - b.cw);
      b = { cx: lerp(b.cx, a.cx, tb), cy: lerp(b.cy, a.cy, tb), cz: lerp(b.cz, a.cz, tb), cw: NEAR_W };
    }
    var pa = finishClipVert(a), pb = finishClipVert(b);
    if (!pa || !pb) return null;
    if ((pa.ndcZ > 1.25 && pb.ndcZ > 1.25) || (pa.ndcZ < -1.25 && pb.ndcZ < -1.25)) return null;
    return [pa, pb];
  }
  function clipPolyNear(pts) {
    var inp = [];
    for (var i = 0; i < pts.length; i++) {
      var v = transformClip(pts[i][0], pts[i][1], pts[i][2]);
      if (!Number.isFinite(v.cw)) return null;
      inp.push(v);
    }
    var out = [];
    for (var k = 0; k < inp.length; k++) {
      var cur = inp[k], prev = inp[(k + inp.length - 1) % inp.length];
      var curIn = cur.cw >= NEAR_W, prevIn = prev.cw >= NEAR_W;
      if (curIn !== prevIn) {
        var t = (NEAR_W - prev.cw) / (cur.cw - prev.cw);
        out.push({
          cx: lerp(prev.cx, cur.cx, t), cy: lerp(prev.cy, cur.cy, t),
          cz: lerp(prev.cz, cur.cz, t), cw: NEAR_W
        });
      }
      if (curIn) out.push(cur);
    }
    if (out.length < 3) return null;
    var proj = [], allFar = true, allBehind = true;
    for (var j = 0; j < out.length; j++) {
      var p = finishClipVert(out[j]);
      if (!p) return null;
      if (p.ndcZ <= 1.25) allFar = false;
      if (p.ndcZ >= -1.25) allBehind = false;
      proj.push(p);
    }
    if (allFar || allBehind) return null;
    return proj;
  }

  function projectPoint(x, y, z) {
    var v = transformClip(x, y, z);
    if (!Number.isFinite(v.cw) || v.cw <= NEAR_W) {
      return { sx: 0, sy: 0, ndcZ: 2, w: Number.isFinite(v.cw) ? v.cw : -1, visible: false };
    }
    var p = finishClipVert(v);
    if (!p) {
      return { sx: 0, sy: 0, ndcZ: 2, w: v.cw, visible: false };
    }
    p.visible = p.ndcZ >= -1.2 && p.ndcZ <= 1.2;
    return p;
  }

  // -- shared 3D geometry emitters ---------------------------------------
  function pushTriLit(arr, off, x0, y0, z0, x1, y1, z1, x2, y2, z2, nx, ny, nz, r, g, b, a) {
    arr[off] = x0; arr[off + 1] = y0; arr[off + 2] = z0;
    arr[off + 3] = nx; arr[off + 4] = ny; arr[off + 5] = nz;
    arr[off + 6] = r; arr[off + 7] = g; arr[off + 8] = b; arr[off + 9] = a;
    arr[off + 10] = x1; arr[off + 11] = y1; arr[off + 12] = z1;
    arr[off + 13] = nx; arr[off + 14] = ny; arr[off + 15] = nz;
    arr[off + 16] = r; arr[off + 17] = g; arr[off + 18] = b; arr[off + 19] = a;
    arr[off + 20] = x2; arr[off + 21] = y2; arr[off + 22] = z2;
    arr[off + 23] = nx; arr[off + 24] = ny; arr[off + 25] = nz;
    arr[off + 26] = r; arr[off + 27] = g; arr[off + 28] = b; arr[off + 29] = a;
    return off + 30;
  }

  function pushLineDyn(buf, x0, y0, z0, x1, y1, z1, r, g, b, a) {
    buf.push(x0, y0, z0, 0, 0, 1, r, g, b, a);
    buf.push(x1, y1, z1, 0, 0, 1, r, g, b, a);
  }

  function pushTriDyn(buf, x0, y0, z0, x1, y1, z1, x2, y2, z2, nx, ny, nz, r, g, b, a) {
    buf.push(
      x0, y0, z0, nx, ny, nz, r, g, b, a,
      x1, y1, z1, nx, ny, nz, r, g, b, a,
      x2, y2, z2, nx, ny, nz, r, g, b, a
    );
  }

  function emitBoxFaces(x0, y0, z0, x1, y1, z1, r, g, b, a, tiltX, tiltY, cx, cy, cz, onTri) {
    var tx = tiltX || 0, ty = tiltY || 0;
    function xf(px, py, pz) {
      if (tx === 0 && ty === 0) return [px, py, pz];
      var dx = px - cx, dy = py - cy, dz = pz - cz;
      return [
        cx + dx + dz * ty,
        cy + dy - dz * tx,
        cz + dz - dx * ty + dy * tx
      ];
    }
    var p000 = xf(x0, y0, z0), p100 = xf(x1, y0, z0), p110 = xf(x1, y1, z0), p010 = xf(x0, y1, z0);
    var p001 = xf(x0, y0, z1), p101 = xf(x1, y0, z1), p111 = xf(x1, y1, z1), p011 = xf(x0, y1, z1);
    onTri(p001, p101, p111, p011, 0, 0, 1, r, g, b, a);
    onTri(p000, p010, p110, p100, 0, 0, -1, r * 0.72, g * 0.72, b * 0.72, a);
    onTri(p000, p100, p101, p001, 0, -1, 0, r * 0.94, g * 0.94, b * 0.94, a);
    onTri(p110, p010, p011, p111, 0, 1, 0, r * 0.80, g * 0.80, b * 0.80, a);
    onTri(p010, p000, p001, p011, -1, 0, 0, r * 0.85, g * 0.85, b * 0.85, a);
    onTri(p100, p110, p111, p101, 1, 0, 0, r * 0.90, g * 0.90, b * 0.90, a);
  }

  function emitWireBox(x0, y0, z0, x1, y1, z1, r, g, b, a, tiltX, tiltY, cx, cy, cz, onLine) {
    var tx = tiltX || 0, ty = tiltY || 0;
    function xf(px, py, pz) {
      if (tx === 0 && ty === 0) return [px, py, pz];
      var dx = px - cx, dy = py - cy, dz = pz - cz;
      return [cx + dx + dz * ty, cy + dy - dz * tx, cz + dz - dx * ty + dy * tx];
    }
    var a0 = xf(x0, y0, z0), b0 = xf(x1, y0, z0), c0 = xf(x1, y1, z0), d0 = xf(x0, y1, z0);
    var a1 = xf(x0, y0, z1), b1 = xf(x1, y0, z1), c1 = xf(x1, y1, z1), d1 = xf(x0, y1, z1);
    onLine(a0, b0, r, g, b, a); onLine(b0, c0, r, g, b, a);
    onLine(c0, d0, r, g, b, a); onLine(d0, a0, r, g, b, a);
    onLine(a1, b1, r, g, b, a); onLine(b1, c1, r, g, b, a);
    onLine(c1, d1, r, g, b, a); onLine(d1, a1, r, g, b, a);
    onLine(a0, a1, r, g, b, a); onLine(b0, b1, r, g, b, a);
    onLine(c0, c1, r, g, b, a); onLine(d0, d1, r, g, b, a);
  }

  // -- WebGL1 engine -----------------------------------------------------
  var gl = null;
  var rendererMode = 'webgl';
  var GL = null;

  var VS_PATH = [
    'attribute vec3 a_pos;',
    'attribute vec3 a_normal;',
    'attribute vec4 a_meta;',
    'uniform mat4 u_mvp;',
    'uniform float u_colorMode;',
    'varying vec3 v_color;',
    'varying vec3 v_normal;',
    'vec3 toolPalette(float idx) {',
    '  if (idx < 0.5) return vec3(0.13, 0.83, 0.93);',
    '  if (idx < 1.5) return vec3(0.98, 0.75, 0.14);',
    '  if (idx < 2.5) return vec3(0.20, 0.83, 0.60);',
    '  if (idx < 3.5) return vec3(0.98, 0.44, 0.52);',
    '  if (idx < 4.5) return vec3(0.65, 0.55, 0.98);',
    '  return vec3(0.96, 0.45, 0.71);',
    '}',
    'vec3 heightRamp(float t) {',
    '  t = clamp(t, 0.0, 1.0);',
    '  if (t < 0.22) return mix(vec3(0.27,0.01,0.33), vec3(0.23,0.32,0.55), t / 0.22);',
    '  if (t < 0.45) return mix(vec3(0.23,0.32,0.55), vec3(0.13,0.57,0.55), (t - 0.22) / 0.23);',
    '  if (t < 0.68) return mix(vec3(0.13,0.57,0.55), vec3(0.37,0.79,0.38), (t - 0.45) / 0.23);',
    '  if (t < 0.85) return mix(vec3(0.37,0.79,0.38), vec3(0.91,0.84,0.24), (t - 0.68) / 0.17);',
    '  return mix(vec3(0.91,0.84,0.24), vec3(1.00,0.57,0.17), (t - 0.85) / 0.15);',
    '}',
    'vec3 speedRamp(float t, float risk) {',
    '  if (risk > 1.5) return vec3(0.97, 0.25, 0.37);',
    '  if (risk > 0.5) return vec3(0.98, 0.72, 0.14);',
    '  t = clamp(t, 0.0, 1.0);',
    '  if (t < 0.35) return mix(vec3(0.14,0.75,0.95), vec3(0.20,0.86,0.62), t / 0.35);',
    '  if (t < 0.72) return mix(vec3(0.20,0.86,0.62), vec3(0.98,0.76,0.16), (t - 0.35) / 0.37);',
    '  return mix(vec3(0.98,0.76,0.16), vec3(0.96,0.32,0.28), (t - 0.72) / 0.28);',
    '}',
    'void main() {',
    '  gl_Position = u_mvp * vec4(a_pos, 1.0);',
    '  v_normal = a_normal;',
    '  float risk = a_meta.w;',
    '  if (u_colorMode > 1.5) {',
    '    v_color = speedRamp(a_meta.z, risk);',
    '  } else if (u_colorMode > 0.5) {',
    '    v_color = risk > 1.5 ? vec3(0.98,0.30,0.42) : heightRamp(a_meta.y);',
    '  } else {',
    '    vec3 base = toolPalette(a_meta.x);',
    '    v_color = risk > 1.5 ? vec3(0.98,0.28,0.38) : (risk > 0.5 ? mix(base, vec3(0.98,0.75,0.14), 0.6) : base);',
    '  }',
    '}'
  ].join('\n');

  var FS_PATH = [
    'precision mediump float;',
    'varying vec3 v_color;',
    'varying vec3 v_normal;',
    'void main() {',
    '  vec3 n = normalize(v_normal);',
    '  vec3 key = normalize(vec3(0.45, -0.52, 0.72));',
    '  vec3 rim = normalize(vec3(-0.62, 0.55, 0.45));',
    '  float diff = max(dot(n, key), 0.0) * 0.62 + max(dot(n, rim), 0.0) * 0.22;',
    '  float hemi = 0.38 + 0.16 * n.z;',
    '  vec3 lit = v_color * clamp(hemi + diff, 0.25, 1.25);',
    '  gl_FragColor = vec4(lit, 1.0);',
    '}'
  ].join('\n');

  var VS_COLOR = [
    'attribute vec3 a_pos;',
    'attribute vec3 a_normal;',
    'attribute vec4 a_color;',
    'uniform mat4 u_mvp;',
    'varying vec3 v_normal;',
    'varying vec4 v_color;',
    'void main() {',
    '  gl_Position = u_mvp * vec4(a_pos, 1.0);',
    '  v_normal = a_normal;',
    '  v_color = a_color;',
    '}'
  ].join('\n');

  var FS_COLOR = [
    'precision mediump float;',
    'uniform float u_useLight;',
    'varying vec3 v_normal;',
    'varying vec4 v_color;',
    'void main() {',
    '  if (u_useLight < 0.5) { gl_FragColor = v_color; return; }',
    '  vec3 n = normalize(v_normal);',
    '  vec3 key = normalize(vec3(0.42, -0.58, 0.70));',
    '  vec3 rim = normalize(vec3(-0.55, 0.55, 0.48));',
    '  float diff = max(dot(n, key), 0.0) * 0.58 + max(dot(n, rim), 0.0) * 0.20;',
    '  float hemi = 0.42 + 0.15 * n.z;',
    '  gl_FragColor = vec4(v_color.rgb * clamp(hemi + diff, 0.30, 1.25), v_color.a);',
    '}'
  ].join('\n');

  function compileShader(ctx, type, src) {
    var sh = ctx.createShader(type);
    ctx.shaderSource(sh, src);
    ctx.compileShader(sh);
    if (!ctx.getShaderParameter(sh, ctx.COMPILE_STATUS)) {
      ctx.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function linkProgram(ctx, vsSrc, fsSrc, attribs) {
    var vs = compileShader(ctx, ctx.VERTEX_SHADER, vsSrc);
    var fs = compileShader(ctx, ctx.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) {
      if (vs) ctx.deleteShader(vs);
      if (fs) ctx.deleteShader(fs);
      return null;
    }
    var prog = ctx.createProgram();
    ctx.attachShader(prog, vs);
    ctx.attachShader(prog, fs);
    if (attribs) {
      for (var name in attribs) {
        if (Object.prototype.hasOwnProperty.call(attribs, name)) {
          ctx.bindAttribLocation(prog, attribs[name], name);
        }
      }
    }
    ctx.linkProgram(prog);
    ctx.detachShader(prog, vs);
    ctx.detachShader(prog, fs);
    ctx.deleteShader(vs);
    ctx.deleteShader(fs);
    if (!ctx.getProgramParameter(prog, ctx.LINK_STATUS)) {
      ctx.deleteProgram(prog);
      return null;
    }
    return prog;
  }

  function initWebGL() {
    var ctx = null;
    try {
      ctx = glCv.getContext('webgl', { antialias: true, alpha: true, preserveDrawingBuffer: false }) ||
            glCv.getContext('experimental-webgl', { antialias: true, alpha: true });
    } catch (err) {
      ctx = null;
    }
    if (!ctx) {
      setRendererMode('canvas3d');
      return;
    }
    var pPath = linkProgram(ctx, VS_PATH, FS_PATH, { a_pos: 0, a_normal: 1, a_meta: 2 });
    var pCol = linkProgram(ctx, VS_COLOR, FS_COLOR, { a_pos: 0, a_normal: 1, a_color: 2 });
    if (!pPath || !pCol) {
      if (pPath) ctx.deleteProgram(pPath);
      if (pCol) ctx.deleteProgram(pCol);
      setRendererMode('canvas3d');
      return;
    }

    gl = ctx;
    GL = {
      pPath: pPath,
      pathLoc: {
        pos: ctx.getAttribLocation(pPath, 'a_pos'),
        norm: ctx.getAttribLocation(pPath, 'a_normal'),
        meta: ctx.getAttribLocation(pPath, 'a_meta'),
        mvp: ctx.getUniformLocation(pPath, 'u_mvp'),
        cmode: ctx.getUniformLocation(pPath, 'u_colorMode')
      },
      pCol: pCol,
      colLoc: {
        pos: ctx.getAttribLocation(pCol, 'a_pos'),
        norm: ctx.getAttribLocation(pCol, 'a_normal'),
        color: ctx.getAttribLocation(pCol, 'a_color'),
        mvp: ctx.getUniformLocation(pCol, 'u_mvp'),
        light: ctx.getUniformLocation(pCol, 'u_useLight')
      },
      extBuf: ctx.createBuffer(),
      extEnd: new Int32Array(Math.max(1, N)),
      trvBuf: ctx.createBuffer(),
      trvEnd: new Int32Array(Math.max(1, N)),
      bedTriBuf: ctx.createBuffer(),
      bedTriCount: 0,
      bedLineBuf: ctx.createBuffer(),
      bedLineCount: 0,
      ghostBuf: ctx.createBuffer(),
      ghostCount: 0,
      dynTriBuf: ctx.createBuffer(),
      dynLineBuf: ctx.createBuffer()
    };

    buildStaticWebGLBuffers();
    setRendererMode('webgl');
  }

  function setRendererMode(modeName) {
    rendererMode = modeName;
    if (modeName === 'webgl') {
      glCv.style.display = 'block';
      rendererBadge.textContent = 'WebGL';
      rendererBadge.classList.remove('fallback');
    } else {
      glCv.style.display = 'none';
      rendererBadge.textContent = 'Canvas3D';
      rendererBadge.classList.add('fallback');
    }
  }

  function buildStaticWebGLBuffers() {
    if (!gl || !GL) return;

    // 1. Extruded segments + Travel segments (uploaded ONCE via STATIC_DRAW)
    var extCount = 0, trvCount = 0;
    for (var i = 0; i < N; i++) {
      if (FR[i].flw > 0) extCount++;
      else trvCount++;
    }
    var extData = new Float32Array(Math.max(1, extCount * 18) * 10);
    var trvData = new Float32Array(Math.max(1, trvCount * 2) * 10);
    var eOff = 0, tOff = 0, eVerts = 0, tVerts = 0;
    var maxZ = Math.max(1, PART.maxZ || 1);
    var maxSpd = Math.max(80, PART.maxSpeed || 220);

    for (var fi = 0; fi < N; fi++) {
      var f = FR[fi];
      var seg = clipSegmentToVisBox(f.x0, f.y0, f.z0, f.x1, f.y1, f.z1);
      var p0 = seg[0], p1 = seg[1];
      var risk = f.sev === 'FAIL' ? 2.0 : ((f.sev === 'WARN' || f.sev === 'SWAP') ? 1.0 : 0.0);
      if (f.flw > 0) {
        var dx = p1[0] - p0[0], dy = p1[1] - p0[1];
        var len = Math.hypot(dx, dy);
        var ux = len > 1e-4 ? dx / len : 1.0;
        var uy = len > 1e-4 ? dy / len : 0.0;
        if (len <= 1e-4) {
          p1 = [p0[0] + 0.36, p0[1], p1[2]];
        }
        var hw = clamp(0.28 + Math.sqrt(f.flw) * 0.06, 0.28, 0.62);
        var tw = hw * 0.64;
        var rx = -uy * hw, ry = ux * hw;
        var tx = -uy * tw, ty = ux * tw;
        var hh = 0.22;
        var z0b = Math.max(0.02, p0[2] - hh * 0.85);
        var z0t = Math.max(z0b + 0.08, p0[2] + hh * 0.25);
        var z1b = Math.max(0.02, p1[2] - hh * 0.85);
        var z1t = Math.max(z1b + 0.08, p1[2] + hh * 0.25);

        var trIdx = Math.abs(f.tr | 0) % TOOL_RGB.length;
        var zn = clamp(p1[2] / maxZ, 0, 1);
        var sn = clamp(f.spd / maxSpd, 0, 1);

        var bl0 = [p0[0] - rx, p0[1] - ry, z0b], br0 = [p0[0] + rx, p0[1] + ry, z0b];
        var tl0 = [p0[0] - tx, p0[1] - ty, z0t], tr0 = [p0[0] + tx, p0[1] + ty, z0t];
        var bl1 = [p1[0] - rx, p1[1] - ry, z1b], br1 = [p1[0] + rx, p1[1] + ry, z1b];
        var tl1 = [p1[0] - tx, p1[1] - ty, z1t], tr1 = [p1[0] + tx, p1[1] + ty, z1t];

        var lnx = -uy * 0.84, lny = ux * 0.84, lnz = 0.54;
        var rnx = uy * 0.84, rny = -ux * 0.84, rnz = 0.54;
        eOff = pushTriLit(extData, eOff, tl0[0], tl0[1], tl0[2], tr0[0], tr0[1], tr0[2], tr1[0], tr1[1], tr1[2], 0, 0, 1, trIdx, zn, sn, risk);
        eOff = pushTriLit(extData, eOff, tl0[0], tl0[1], tl0[2], tr1[0], tr1[1], tr1[2], tl1[0], tl1[1], tl1[2], 0, 0, 1, trIdx, zn, sn, risk);
        eOff = pushTriLit(extData, eOff, bl0[0], bl0[1], bl0[2], tl0[0], tl0[1], tl0[2], tl1[0], tl1[1], tl1[2], lnx, lny, lnz, trIdx, zn, sn, risk);
        eOff = pushTriLit(extData, eOff, bl0[0], bl0[1], bl0[2], tl1[0], tl1[1], tl1[2], bl1[0], bl1[1], bl1[2], lnx, lny, lnz, trIdx, zn, sn, risk);
        eOff = pushTriLit(extData, eOff, tr0[0], tr0[1], tr0[2], br0[0], br0[1], br0[2], br1[0], br1[1], br1[2], rnx, rny, rnz, trIdx, zn, sn, risk);
        eOff = pushTriLit(extData, eOff, tr0[0], tr0[1], tr0[2], br1[0], br1[1], br1[2], tr1[0], tr1[1], tr1[2], rnx, rny, rnz, trIdx, zn, sn, risk);
        eVerts += 18;
      } else {
        var r = risk >= 1.5 ? 0.96 : (risk >= 0.5 ? 0.98 : 0.35);
        var g = risk >= 1.5 ? 0.26 : (risk >= 0.5 ? 0.75 : 0.72);
        var b = risk >= 1.5 ? 0.38 : (risk >= 0.5 ? 0.16 : 0.96);
        var al = risk >= 0.5 ? 0.85 : 0.28;
        trvData[tOff] = p0[0]; trvData[tOff + 1] = p0[1]; trvData[tOff + 2] = p0[2];
        trvData[tOff + 3] = 0; trvData[tOff + 4] = 0; trvData[tOff + 5] = 1;
        trvData[tOff + 6] = r; trvData[tOff + 7] = g; trvData[tOff + 8] = b; trvData[tOff + 9] = al;
        trvData[tOff + 10] = p1[0]; trvData[tOff + 11] = p1[1]; trvData[tOff + 12] = p1[2];
        trvData[tOff + 13] = 0; trvData[tOff + 14] = 0; trvData[tOff + 15] = 1;
        trvData[tOff + 16] = r; trvData[tOff + 17] = g; trvData[tOff + 18] = b; trvData[tOff + 19] = al;
        tOff += 20;
        tVerts += 2;
      }
      if (fi < GL.extEnd.length) GL.extEnd[fi] = eVerts;
      if (fi < GL.trvEnd.length) GL.trvEnd[fi] = tVerts;
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, GL.extBuf);
    gl.bufferData(gl.ARRAY_BUFFER, extData, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, GL.trvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, trvData, gl.STATIC_DRAW);

    // 2. Bed slab + CoreXY enclosure struts + grid lines
    var bedTris = [], bedLines = [];
    function bTri(a, b, c, d, nx, ny, nz, cr, cg, cb, ca) {
      pushTriDyn(bedTris, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], nx, ny, nz, cr, cg, cb, ca);
      pushTriDyn(bedTris, a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2], nx, ny, nz, cr, cg, cb, ca);
    }
    function bLine(a, b, cr, cg, cb, ca) {
      pushLineDyn(bedLines, a[0], a[1], a[2], b[0], b[1], b[2], cr, cg, cb, ca);
    }
    // Dark brushed PEI sheet & base bezel
    emitBoxFaces(0, 0, -2.5, BED.x, BED.y, 0.0, 0.065, 0.095, 0.165, 1.0, 0, 0, 0, 0, 0, bTri);
    emitBoxFaces(-8, -8, -5.0, BED.x + 8, BED.y + 8, -2.5, 0.035, 0.055, 0.100, 1.0, 0, 0, 0, 0, 0, bTri);
    // Corner CoreXY vertical posts & top frame rails
    var pw = 2.8, ph = BED.z;
    var corners = [[0, 0], [BED.x, 0], [BED.x, BED.y], [0, BED.y]];
    for (var ci = 0; ci < 4; ci++) {
      var cx = corners[ci][0], cy = corners[ci][1];
      var sx = cx === 0 ? -pw : 0, sy = cy === 0 ? -pw : 0;
      emitBoxFaces(cx + sx, cy + sy, 0, cx + sx + pw, cy + sy + pw, ph, 0.18, 0.28, 0.42, 0.28, 0, 0, 0, 0, 0, bTri);
    }
    emitBoxFaces(-pw, -pw, ph, BED.x + pw, 0, ph + pw, 0.22, 0.34, 0.50, 0.32, 0, 0, 0, 0, 0, bTri);
    emitBoxFaces(-pw, BED.y, ph, BED.x + pw, BED.y + pw, ph + pw, 0.22, 0.34, 0.50, 0.32, 0, 0, 0, 0, 0, bTri);
    emitBoxFaces(-pw, 0, ph, 0, BED.y, ph + pw, 0.22, 0.34, 0.50, 0.32, 0, 0, 0, 0, 0, bTri);
    emitBoxFaces(BED.x, 0, ph, BED.x + pw, BED.y, ph + pw, 0.22, 0.34, 0.50, 0.32, 0, 0, 0, 0, 0, bTri);

    // Adaptive minor / major PEI grid (capped <= ~200 lines per axis)
    var majorGridStep = (BED_GRID_STEP <= 10 || BED_GRID_STEP === 25 || BED_GRID_STEP === 50) ? 50 : BED_GRID_STEP * 5;
    for (var xmm = BED_GRID_STEP; xmm < BED.x - 0.01; xmm += BED_GRID_STEP) {
      var majX = (Math.abs(xmm % majorGridStep) < 0.01);
      bLine([xmm, 0, 0.05], [xmm, BED.y, 0.05], majX ? 0.36 : 0.22, majX ? 0.46 : 0.30, majX ? 0.60 : 0.42, majX ? 0.55 : 0.25);
    }
    for (var ymm = BED_GRID_STEP; ymm < BED.y - 0.01; ymm += BED_GRID_STEP) {
      var majY = (Math.abs(ymm % majorGridStep) < 0.01);
      bLine([0, ymm, 0.05], [BED.x, ymm, 0.05], majY ? 0.36 : 0.22, majY ? 0.46 : 0.30, majY ? 0.60 : 0.42, majY ? 0.55 : 0.25);
    }
    // Bed outer border
    bLine([0, 0, 0.08], [BED.x, 0, 0.08], 0.42, 0.52, 0.66, 0.85);
    bLine([BED.x, 0, 0.08], [BED.x, BED.y, 0.08], 0.42, 0.52, 0.66, 0.85);
    bLine([BED.x, BED.y, 0.08], [0, BED.y, 0.08], 0.42, 0.52, 0.66, 0.85);
    bLine([0, BED.y, 0.08], [0, 0, 0.08], 0.42, 0.52, 0.66, 0.85);

    // Cyan usable print zone outline
    bLine([USABLE[0], USABLE[1], 0.14], [USABLE[2], USABLE[1], 0.14], 0.13, 0.83, 0.93, 0.78);
    bLine([USABLE[2], USABLE[1], 0.14], [USABLE[2], USABLE[3], 0.14], 0.13, 0.83, 0.93, 0.78);
    bLine([USABLE[2], USABLE[3], 0.14], [USABLE[0], USABLE[3], 0.14], 0.13, 0.83, 0.93, 0.78);
    bLine([USABLE[0], USABLE[3], 0.14], [USABLE[0], USABLE[1], 0.14], 0.13, 0.83, 0.93, 0.78);

    // Origin XYZ gizmo + 10mm ticks
    var axLen = Math.min(48, Math.min(BED.x, BED.y) * 0.25);
    bLine([0, 0, 0.25], [axLen, 0, 0.25], 0.98, 0.36, 0.48, 0.95);
    bLine([0, 0, 0.25], [0, axLen, 0.25], 0.22, 0.86, 0.58, 0.95);
    bLine([0, 0, 0.25], [0, 0, axLen], 0.24, 0.74, 0.98, 0.95);
    for (var tk = 10; tk < axLen; tk += 10) {
      bLine([tk, -2, 0.25], [tk, 2, 0.25], 0.98, 0.36, 0.48, 0.85);
      bLine([-2, tk, 0.25], [2, tk, 0.25], 0.22, 0.86, 0.58, 0.85);
      bLine([-2, 0, tk], [2, 0, tk], 0.24, 0.74, 0.98, 0.85);
    }

    // CoreXY enclosure outline wire
    emitWireBox(0, 0, 0, BED.x, BED.y, ph, 0.25, 0.48, 0.72, 0.22, 0, 0, 0, 0, 0, bLine);

    GL.bedTriCount = bedTris.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, GL.bedTriBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bedTris), gl.STATIC_DRAW);

    GL.bedLineCount = bedLines.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, GL.bedLineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bedLines), gl.STATIC_DRAW);

    // 3. Translucent 3D Ghost Mesh extruded from GRID (uploaded ONCE)
    var ghostTris = [];
    if (GRID.length && GRID_MAX > 0) {
      var rows = GRID.length, cols = 0;
      for (var cr = 0; cr < rows; cr++) {
        if (Array.isArray(GRID[cr]) && GRID[cr].length > cols) cols = GRID[cr].length;
      }
      var cw = BED.x / Math.max(1, cols), ch = BED.y / Math.max(1, rows);
      for (var gr = 0; cols > 0 && gr < rows; gr++) {
        var rowArr = GRID[gr];
        if (!Array.isArray(rowArr)) continue;
        for (var gc = 0; gc < cols; gc++) {
          var hv = num(rowArr[gc], 0);
          if (hv <= 0.04) continue;
          var h = clamp(hv, 0.04, BED.z * 1.12);
          var rgb = rampRGB01(Math.pow(h / GRID_MAX, 0.62));
          var gx0 = gc * cw, gx1 = (gc + 1) * cw;
          var gy0 = gr * ch, gy1 = (gr + 1) * ch;
          var a = 0.28;
          pushTriDyn(ghostTris, gx0, gy0, h, gx1, gy0, h, gx1, gy1, h, 0, 0, 1, rgb[0], rgb[1], rgb[2], a);
          pushTriDyn(ghostTris, gx0, gy0, h, gx1, gy1, h, gx0, gy1, h, 0, 0, 1, rgb[0], rgb[1], rgb[2], a);
          var prevR = Array.isArray(GRID[gr - 1]) ? GRID[gr - 1] : null;
          var nextR = Array.isArray(GRID[gr + 1]) ? GRID[gr + 1] : null;
          var nL = gc > 0 ? clamp(num(rowArr[gc - 1], 0), 0, BED.z * 1.12) : 0;
          var nR = gc + 1 < cols ? clamp(num(rowArr[gc + 1], 0), 0, BED.z * 1.12) : 0;
          var nB = prevR ? clamp(num(prevR[gc], 0), 0, BED.z * 1.12) : 0;
          var nT = nextR ? clamp(num(nextR[gc], 0), 0, BED.z * 1.12) : 0;
          if (h > nL + 0.06) {
            pushTriDyn(ghostTris, gx0, gy1, nL, gx0, gy0, nL, gx0, gy0, h, -1, 0, 0, rgb[0], rgb[1], rgb[2], a * 0.85);
            pushTriDyn(ghostTris, gx0, gy1, nL, gx0, gy0, h, gx0, gy1, h, -1, 0, 0, rgb[0], rgb[1], rgb[2], a * 0.85);
          }
          if (h > nR + 0.06) {
            pushTriDyn(ghostTris, gx1, gy0, nR, gx1, gy1, nR, gx1, gy1, h, 1, 0, 0, rgb[0], rgb[1], rgb[2], a * 0.85);
            pushTriDyn(ghostTris, gx1, gy0, nR, gx1, gy1, h, gx1, gy0, h, 1, 0, 0, rgb[0], rgb[1], rgb[2], a * 0.85);
          }
          if (h > nB + 0.06) {
            pushTriDyn(ghostTris, gx0, gy0, nB, gx1, gy0, nB, gx1, gy0, h, 0, -1, 0, rgb[0], rgb[1], rgb[2], a * 0.9);
            pushTriDyn(ghostTris, gx0, gy0, nB, gx1, gy0, h, gx0, gy0, h, 0, -1, 0, rgb[0], rgb[1], rgb[2], a * 0.9);
          }
          if (h > nT + 0.06) {
            pushTriDyn(ghostTris, gx1, gy1, nT, gx0, gy1, nT, gx0, gy1, h, 0, 1, 0, rgb[0], rgb[1], rgb[2], a * 0.8);
            pushTriDyn(ghostTris, gx1, gy1, nT, gx0, gy1, h, gx1, gy1, h, 0, 1, 0, rgb[0], rgb[1], rgb[2], a * 0.8);
          }
        }
      }
    }
    GL.ghostCount = ghostTris.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, GL.ghostBuf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array(ghostTris.length ? ghostTris : [0]),
      gl.STATIC_DRAW
    );
  }

  function bindColorAttribs(buf) {
    var loc = GL.colLoc;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    if (loc.pos >= 0) {
      gl.enableVertexAttribArray(loc.pos);
      gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 40, 0);
    }
    if (loc.norm >= 0) {
      gl.enableVertexAttribArray(loc.norm);
      gl.vertexAttribPointer(loc.norm, 3, gl.FLOAT, false, 40, 12);
    }
    if (loc.color >= 0) {
      gl.enableVertexAttribArray(loc.color);
      gl.vertexAttribPointer(loc.color, 4, gl.FLOAT, false, 40, 24);
    }
  }

  function buildDynamicScene(now) {
    var dynTris = [], dynLines = [];
    var flash = (!REDUCED_MOTION && Math.sin(now * 0.022) > 0) ? 1.0 : 0.45;
    var gCrash = now < gantryCrashUntil;
    var tCrash = now < toolheadCrashUntil;
    var anyFail = now < failUntil;
    var anyWarn = !anyFail && now < warnUntil;
    var px = CUR.x, py = CUR.y, pz = CUR.z + SPRING.recoilZ;
    var tx = SPRING.tiltX, ty = SPRING.tiltY;

    function dTri(a, b, c, d, nx, ny, nz, r, g, bl, al) {
      pushTriDyn(dynTris, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], nx, ny, nz, r, g, bl, al);
      pushTriDyn(dynTris, a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2], nx, ny, nz, r, g, bl, al);
    }
    function dLine(a, b, r, g, bl, al) {
      pushLineDyn(dynLines, a[0], a[1], a[2], b[0], b[1], b[2], r, g, bl, al);
    }

    // Active partial move (between frame start and interpolated nozzle)
    var curF = FR[idx];
    if (curF && curF.flw > 0) {
      var seg = clipSegmentToVisBox(curF.x0, curF.y0, curF.z0, CUR.rawX, CUR.rawY, CUR.rawZ);
      var sp0 = seg[0], sp1 = [px, py, CUR.z];
      var sdx = sp1[0] - sp0[0], sdy = sp1[1] - sp0[1];
      var slen = Math.hypot(sdx, sdy);
      if (slen > 0.05) {
        var sux = sdx / slen, suy = sdy / slen;
        var shw = 0.45;
        var srx = -suy * shw, sry = sux * shw;
        var sz0 = Math.max(0.04, sp0[2] + 0.06), sz1 = Math.max(0.04, sp1[2] + 0.06);
        var cRGB = frameColorRGB(curF, colorMode);
        dTri(
          [sp0[0] - srx, sp0[1] - sry, sz0],
          [sp0[0] + srx, sp0[1] + sry, sz0],
          [sp1[0] + srx, sp1[1] + sry, sz1],
          [sp1[0] - srx, sp1[1] - sry, sz1],
          0, 0, 1, Math.min(1, cRGB[0] + 0.18), Math.min(1, cRGB[1] + 0.18), Math.min(1, cRGB[2] + 0.18), 1.0
        );
      }
    } else if (curF && (showTravels || curF.sev === 'FAIL' || curF.sev === 'WARN' || curF.sev === 'SWAP')) {
      var tseg = clipSegmentToVisBox(curF.x0, curF.y0, curF.z0, CUR.rawX, CUR.rawY, CUR.rawZ);
      var tRisk = curF.sev === 'FAIL' ? 2 : ((curF.sev === 'WARN' || curF.sev === 'SWAP') ? 1 : 0);
      var tR = tRisk >= 2 ? 0.98 : (tRisk === 1 ? 0.98 : 0.42);
      var tG = tRisk >= 2 ? 0.28 : (tRisk === 1 ? 0.75 : 0.78);
      var tB = tRisk >= 2 ? 0.40 : (tRisk === 1 ? 0.16 : 0.98);
      dLine(tseg[0], [px, py, CUR.z], tR, tG, tB, tRisk > 0 ? 0.92 : 0.45);
    }

    // Twin Y rails & X-Gantry Crossbar locked to Z = pz + GANTRY_Z_MIN
    var gxZ = Math.max(4, pz + GANTRY_Z_MIN);
    var railZ = gxZ + 2.5;
    emitBoxFaces(-7, -4, railZ - 2.2, -1.5, BED.y + 4, railZ + 2.2, 0.36, 0.44, 0.56, 0.85, 0, 0, 0, 0, 0, dTri);
    emitBoxFaces(BED.x + 1.5, -4, railZ - 2.2, BED.x + 7, BED.y + 4, railZ + 2.2, 0.36, 0.44, 0.56, 0.85, 0, 0, 0, 0, 0, dTri);

    var gR = gCrash ? lerp(0.96, 1.0, flash) : 0.58;
    var gG = gCrash ? lerp(0.18, 0.65, flash) : 0.66;
    var gB = gCrash ? 0.22 : 0.78;
    emitBoxFaces(-4, py - 4.2, gxZ, BED.x + 4, py + 4.2, gxZ + 6.5, gR, gG, gB, 0.94, 0, 0, 0, 0, 0, dTri);
    if (gCrash) {
      emitWireBox(-5, py - 5.2, gxZ - 0.8, BED.x + 5, py + 5.2, gxZ + 7.4, 1.0, 0.25, 0.35, 0.95, 0, 0, 0, 0, 0, dLine);
    }

    // 4-Zone Asymmetric Toolhead
    for (var zi = 0; zi < ZONES.length; zi++) {
      var z = ZONES[zi];
      var zName = z.name.toLowerCase();
      var zLo = pz + z.z_min_mm;
      var zHi = pz + z.z_max_mm;
      if (zName.indexOf('nozzle') >= 0) {
        var rTop = clamp(Math.max(z.dx_neg_mm, z.dx_pos_mm), 1.4, 4.5);
        var rBot = 0.45;
        for (var k = 0; k < 8; k++) {
          var a0 = (k / 8) * Math.PI * 2, a1 = ((k + 1) / 8) * Math.PI * 2;
          var am = (a0 + a1) * 0.5;
          var c0x = px + Math.cos(a0) * rBot, c0y = py + Math.sin(a0) * rBot;
          var c1x = px + Math.cos(a1) * rBot, c1y = py + Math.sin(a1) * rBot;
          var u0x = px + Math.cos(a0) * rTop, u0y = py + Math.sin(a0) * rTop;
          var u1x = px + Math.cos(a1) * rTop, u1y = py + Math.sin(a1) * rTop;
          dTri([c0x, c0y, zLo], [c1x, c1y, zLo], [u1x, u1y, zHi], [u0x, u0y, zHi],
               Math.cos(am) * 0.85, Math.sin(am) * 0.85, -0.4, 0.88, 0.68, 0.26, 0.98);
        }
        if (CUR.flw > 0) {
          emitBoxFaces(px - 0.8, py - 0.8, zLo - 0.3, px + 0.8, py + 0.8, zLo + 0.9, 1.0, 0.52, 0.14, 0.95, 0, 0, px, py, pz, dTri);
        }
        if (showZones) {
          emitWireBox(px - z.dx_neg_mm, py - z.dy_neg_mm, zLo, px + z.dx_pos_mm, py + z.dy_pos_mm, zHi,
                      0.22, 0.85, 0.98, 0.65, tx, ty, px, py, pz, dLine);
        }
      } else if (zName.indexOf('sock') >= 0) {
        emitBoxFaces(px - z.dx_neg_mm * 0.68, py - z.dy_neg_mm * 0.62, zLo,
                     px + z.dx_pos_mm * 0.68, py + z.dy_pos_mm * 0.62, zHi,
                     0.08, 0.64, 0.62, 0.94, tx, ty, px, py, pz, dTri);
        if (showZones) {
          emitWireBox(px - z.dx_neg_mm, py - z.dy_neg_mm, zLo, px + z.dx_pos_mm, py + z.dy_pos_mm, zHi,
                      0.20, 0.84, 0.62, 0.55, tx, ty, px, py, pz, dLine);
        }
      } else if (zName.indexOf('gantry') >= 0) {
        if (showZones) {
          var gzLo = Math.max(4, zLo);
          var gzHi = gzLo + Math.min(12, Math.max(6, z.z_max_mm - z.z_min_mm));
          var gx0 = clamp(px - z.dx_neg_mm, -5, BED.x + 5);
          var gx1 = clamp(px + z.dx_pos_mm, -5, BED.x + 5);
          var gy0 = clamp(py - z.dy_neg_mm, -5, BED.y + 5);
          var gy1 = clamp(py + z.dy_pos_mm, -5, BED.y + 5);
          var barY0 = clamp(py - Math.min(z.dy_neg_mm, 14), -5, BED.y + 5);
          var barY1 = clamp(py + Math.min(z.dy_pos_mm, 14), -5, BED.y + 5);
          var gcR = gCrash ? 1.0 : 0.65, gcG = gCrash ? 0.24 : 0.55, gcB = gCrash ? 0.38 : 0.98;
          emitWireBox(gx0, barY0, gzLo, gx1, barY1, gzHi,
                      gcR, gcG, gcB, gCrash ? 0.92 : 0.55, 0, 0, px, py, pz, dLine);
          if (gy1 - gy0 > barY1 - barY0 + 2) {
            dLine([gx0, gy0, gzLo], [gx1, gy0, gzLo], gcR, gcG, gcB, gCrash ? 0.62 : 0.24);
            dLine([gx1, gy0, gzLo], [gx1, gy1, gzLo], gcR, gcG, gcB, gCrash ? 0.62 : 0.24);
            dLine([gx1, gy1, gzLo], [gx0, gy1, gzLo], gcR, gcG, gcB, gCrash ? 0.62 : 0.24);
            dLine([gx0, gy1, gzLo], [gx0, gy0, gzLo], gcR, gcG, gcB, gCrash ? 0.62 : 0.24);
          }
        }
      } else {
        // Duct shroud & main carriage housing (asymmetric!)
        var hR = (tCrash || anyFail) ? lerp(0.96, 1.0, flash) : (anyWarn ? lerp(0.55, 0.85, flash) : 0.18);
        var hG = (tCrash || anyFail) ? 0.22 : (anyWarn ? 0.48 : 0.27);
        var hB = (tCrash || anyFail) ? 0.34 : (anyWarn ? 0.14 : 0.40);
        // Core carriage block
        emitBoxFaces(px - Math.min(18, z.dx_neg_mm * 0.72), py - Math.min(20, z.dy_neg_mm * 0.58), zLo + 2.0,
                     px + Math.min(18, z.dx_pos_mm * 0.72), py + Math.min(24, z.dy_pos_mm * 0.56), zHi,
                     hR, hG, hB, 0.95, tx, ty, px, py, pz, dTri);
        // Asymmetric rear/side cooling shroud skirt
        emitBoxFaces(px - z.dx_neg_mm * 0.82, py - z.dy_neg_mm * 0.78, zLo,
                     px + z.dx_pos_mm * 0.82, py + z.dy_pos_mm * 0.82, zLo + (zHi - zLo) * 0.48,
                     (tCrash || anyFail) ? 0.95 : 0.14, (tCrash || anyFail) ? 0.32 : 0.22, (tCrash || anyFail) ? 0.38 : 0.34,
                     0.72, tx, ty, px, py, pz, dTri);
        // Glowing visor LED bar on front (-Y)
        emitBoxFaces(px - 10, py - Math.min(20.6, z.dy_neg_mm * 0.6), zLo + 6,
                     px + 10, py - Math.min(19.6, z.dy_neg_mm * 0.55), zLo + 9,
                     anyFail ? 1.0 : (anyWarn ? 0.98 : 0.15), anyFail ? 0.28 : (anyWarn ? 0.75 : 0.86), anyFail ? 0.40 : (anyWarn ? 0.14 : 0.96), 0.98,
                     tx, ty, px, py, pz, dTri);
        if (showZones) {
          emitWireBox(px - z.dx_neg_mm, py - z.dy_neg_mm, zLo, px + z.dx_pos_mm, py + z.dy_pos_mm, zHi,
                      (tCrash || anyFail) ? 0.98 : 0.98, (tCrash || anyFail) ? 0.25 : 0.75, (tCrash || anyFail) ? 0.38 : 0.16,
                      (tCrash || anyFail) ? 0.92 : 0.52, tx, ty, px, py, pz, dLine);
        }
      }
    }

    // Pulsing 3D finding beacons
    var pulse = 0.75 + 0.25 * Math.sin(now * 0.005);
    for (var bi = 0; bi < FIND.length; bi++) {
      var fn = FIND[bi];
      if (!fn.hasCoords) continue;
      var fp = clampVisPoint(fn.x, fn.y, fn.z);
      var fz = Math.max(0.5, fp[2]);
      var sev = (fn.severity || '').toUpperCase();
      var br = sev === 'FAIL' ? 0.98 : (sev === 'WARN' ? 0.98 : 0.25);
      var bg = sev === 'FAIL' ? 0.26 : (sev === 'WARN' ? 0.75 : 0.82);
      var bb = sev === 'FAIL' ? 0.38 : (sev === 'WARN' ? 0.16 : 0.98);
      var rad = 2.6 * pulse;
      var topZ = fz + 7.5;
      dTri([fp[0] - rad, fp[1], topZ], [fp[0], fp[1] - rad, topZ], [fp[0], fp[1], topZ + rad * 1.4], [fp[0], fp[1], topZ + rad * 1.4], -0.7, -0.7, 0.5, br, bg, bb, 0.92);
      dTri([fp[0], fp[1] - rad, topZ], [fp[0] + rad, fp[1], topZ], [fp[0], fp[1], topZ + rad * 1.4], [fp[0], fp[1], topZ + rad * 1.4], 0.7, -0.7, 0.5, br, bg, bb, 0.92);
      dTri([fp[0] + rad, fp[1], topZ], [fp[0], fp[1] + rad, topZ], [fp[0], fp[1], topZ + rad * 1.4], [fp[0], fp[1], topZ + rad * 1.4], 0.7, 0.7, 0.5, br, bg, bb, 0.92);
      dTri([fp[0], fp[1] + rad, topZ], [fp[0] - rad, fp[1], topZ], [fp[0], fp[1], topZ + rad * 1.4], [fp[0], fp[1], topZ + rad * 1.4], -0.7, 0.7, 0.5, br, bg, bb, 0.92);
      dLine([fp[0], fp[1], Math.max(0.1, fz - 1)], [fp[0], fp[1], topZ], br, bg, bb, 0.85);
    }

    // Expanding 3D crash shockwave ring
    if (crashRing && now < crashRing.until) {
      var rp = 1.0 - clamp((crashRing.until - now) / crashRing.dur, 0, 1);
      var rIn = 2.0 + rp * 18.0;
      var rOut = rIn + 2.0;
      var rAl = (1.0 - rp) * 0.88;
      var rc = crashRing.rgb;
      for (var rk = 0; rk < 12; rk++) {
        var ra0 = (rk / 12) * Math.PI * 2, ra1 = ((rk + 1) / 12) * Math.PI * 2;
        dTri(
          [crashRing.x + Math.cos(ra0) * rIn, crashRing.y + Math.sin(ra0) * rIn, crashRing.z],
          [crashRing.x + Math.cos(ra0) * rOut, crashRing.y + Math.sin(ra0) * rOut, crashRing.z],
          [crashRing.x + Math.cos(ra1) * rOut, crashRing.y + Math.sin(ra1) * rOut, crashRing.z],
          [crashRing.x + Math.cos(ra1) * rIn, crashRing.y + Math.sin(ra1) * rIn, crashRing.z],
          0, 0, 1, rc[0], rc[1], rc[2], rAl
        );
      }
    }

    // Out-of-bounds tether line from bed edge to last valid point
    if (CUR.oob && curF) {
      var cl = clipSegmentToVisBox(curF.x0, curF.y0, curF.z0, CUR.rawX, CUR.rawY, CUR.rawZ);
      dLine(cl[0], cl[1], 1.0, 0.25, 0.36, 0.98);
    }

    // 3D particles: velocity-streaked sparks, extruded 3D ribbon spaghetti, confetti
    for (var si = 0; si < sparks.length; si++) {
      var sp = sparks[si];
      var sa = clamp(sp.life / sp.max, 0, 1);
      var sz = sp.size;
      var vLen = Math.hypot(sp.vx, sp.vy, sp.vz);
      if (vLen > 2) {
        var invV = 1.0 / vLen;
        var ux = sp.vx * invV, uy = sp.vy * invV, uz = sp.vz * invV;
        var tailLen = clamp(vLen * 0.055, 2.4, 10.5) * (0.4 + 0.6 * sa);
        var txp = sp.x - ux * tailLen, typ = sp.y - uy * tailLen, tzp = Math.max(0.15, sp.z - uz * tailLen);
        var px1 = -uy, py1 = ux;
        var plen = Math.hypot(px1, py1);
        if (plen < 1e-4) { px1 = 1; py1 = 0; } else { px1 /= plen; py1 /= plen; }
        var rx = px1 * sz * 0.72, ry = py1 * sz * 0.72;
        dTri(
          [txp - rx * 0.2, typ - ry * 0.2, tzp],
          [txp + rx * 0.2, typ + ry * 0.2, tzp],
          [sp.x + rx, sp.y + ry, sp.z],
          [sp.x - rx, sp.y - ry, sp.z],
          0, 0, 1, sp.rgb[0], sp.rgb[1], sp.rgb[2], sa
        );
        dTri(
          [txp, typ, tzp - sz * 0.25],
          [txp, typ, tzp + sz * 0.25],
          [sp.x, sp.y, sp.z + sz * 0.75],
          [sp.x, sp.y, sp.z - sz * 0.75],
          px1, py1, 0, Math.min(1, sp.rgb[0] + 0.25), Math.min(1, sp.rgb[1] + 0.25), Math.min(1, sp.rgb[2] + 0.25), sa
        );
      } else {
        emitBoxFaces(sp.x - sz, sp.y - sz, sp.z - sz, sp.x + sz, sp.y + sz, sp.z + sz,
                     sp.rgb[0], sp.rgb[1], sp.rgb[2], sa, 0, 0, 0, 0, 0, dTri);
      }
    }
    for (var ni = 0; ni < noodles.length; ni++) {
      var nd = noodles[ni];
      var na = clamp(nd.life / nd.max, 0, 1) * 0.94;
      var nw = 0.62;
      for (var np = 0; np < nd.pts.length - 1; np++) {
        var pa = nd.pts[np], pb = nd.pts[np + 1];
        var ndx = pb[0] - pa[0], ndy = pb[1] - pa[1];
        var nlen = Math.hypot(ndx, ndy);
        var nrx = nlen > 1e-4 ? (-ndy / nlen) * nw : nw;
        var nry = nlen > 1e-4 ? (ndx / nlen) * nw : 0;
        dTri(
          [pa[0] - nrx, pa[1] - nry, pa[2]],
          [pa[0] + nrx, pa[1] + nry, pa[2]],
          [pb[0] + nrx, pb[1] + nry, pb[2]],
          [pb[0] - nrx, pb[1] - nry, pb[2]],
          0, 0, 1, nd.rgb[0], nd.rgb[1], nd.rgb[2], na
        );
        dTri(
          [pa[0], pa[1], Math.max(0.15, pa[2] - nw * 0.55)],
          [pa[0], pa[1], pa[2] + nw * 0.55],
          [pb[0], pb[1], pb[2] + nw * 0.55],
          [pb[0], pb[1], Math.max(0.15, pb[2] - nw * 0.55)],
          nrx / nw, nry / nw, 0.3, nd.rgb[0] * 0.9, nd.rgb[1] * 0.9, nd.rgb[2] * 0.9, na
        );
      }
    }
    for (var ci = 0; ci < confetti.length; ci++) {
      var cf = confetti[ci];
      var ca = clamp(cf.life / cf.max, 0, 1);
      var cs = cf.size;
      var cTilt = Math.sin(cf.spin);
      dTri(
        [cf.x - cs, cf.y - cs * cTilt, cf.z],
        [cf.x + cs, cf.y - cs * cTilt, cf.z],
        [cf.x + cs, cf.y + cs * cTilt, cf.z + cs * 0.7],
        [cf.x - cs, cf.y + cs * cTilt, cf.z + cs * 0.7],
        0, 0, 1, cf.rgb[0], cf.rgb[1], cf.rgb[2], ca
      );
    }

    return { tris: dynTris, lines: dynLines };
  }

  function renderWebGL(now) {
    if (!gl || !GL) return;
    gl.viewport(0, 0, gl.drawingBufferWidth || PX_W, gl.drawingBufferHeight || PX_H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // 1. Bed & enclosure static geometry
    gl.useProgram(GL.pCol);
    gl.uniformMatrix4fv(GL.colLoc.mvp, false, MVP);
    if (GL.bedTriCount > 0) {
      gl.uniform1f(GL.colLoc.light, 1.0);
      bindColorAttribs(GL.bedTriBuf);
      gl.drawArrays(gl.TRIANGLES, 0, GL.bedTriCount);
    }
    if (GL.bedLineCount > 0) {
      gl.uniform1f(GL.colLoc.light, 0.0);
      bindColorAttribs(GL.bedLineBuf);
      gl.drawArrays(gl.LINES, 0, GL.bedLineCount);
    }

    // 2. Static extruded filament VBO up to current frame (O(1) drawArrays!)
    var doneIdx = (playing && N > 1) ? (idx - 1) : idx;
    var extDraw = (N && doneIdx >= 0) ? GL.extEnd[Math.min(N - 1, doneIdx)] : 0;
    if (extDraw > 0) {
      gl.useProgram(GL.pPath);
      gl.uniformMatrix4fv(GL.pathLoc.mvp, false, MVP);
      gl.uniform1f(GL.pathLoc.cmode, colorMode);
      gl.bindBuffer(gl.ARRAY_BUFFER, GL.extBuf);
      if (GL.pathLoc.pos >= 0) {
        gl.enableVertexAttribArray(GL.pathLoc.pos);
        gl.vertexAttribPointer(GL.pathLoc.pos, 3, gl.FLOAT, false, 40, 0);
      }
      if (GL.pathLoc.norm >= 0) {
        gl.enableVertexAttribArray(GL.pathLoc.norm);
        gl.vertexAttribPointer(GL.pathLoc.norm, 3, gl.FLOAT, false, 40, 12);
      }
      if (GL.pathLoc.meta >= 0) {
        gl.enableVertexAttribArray(GL.pathLoc.meta);
        gl.vertexAttribPointer(GL.pathLoc.meta, 4, gl.FLOAT, false, 40, 24);
      }
      gl.drawArrays(gl.TRIANGLES, 0, extDraw);
    }

    // 3. Travel segments (optional)
    var trvDraw = (showTravels && N && doneIdx >= 0) ? GL.trvEnd[Math.min(N - 1, doneIdx)] : 0;
    if (trvDraw > 0) {
      gl.useProgram(GL.pCol);
      gl.uniformMatrix4fv(GL.colLoc.mvp, false, MVP);
      gl.uniform1f(GL.colLoc.light, 0.0);
      bindColorAttribs(GL.trvBuf);
      gl.drawArrays(gl.LINES, 0, trvDraw);
    }

    // 4. Optional translucent 3D terrain ghost mesh
    if (showGhost && GL.ghostCount > 0) {
      gl.depthMask(false);
      gl.useProgram(GL.pCol);
      gl.uniformMatrix4fv(GL.colLoc.mvp, false, MVP);
      gl.uniform1f(GL.colLoc.light, 1.0);
      bindColorAttribs(GL.ghostBuf);
      gl.drawArrays(gl.TRIANGLES, 0, GL.ghostCount);
      gl.depthMask(true);
    }

    // 5. Dynamic gantry + 4-zone toolhead + beacons + 3D particles
    var dyn = buildDynamicScene(now);
    gl.useProgram(GL.pCol);
    gl.uniformMatrix4fv(GL.colLoc.mvp, false, MVP);
    if (dyn.tris.length) {
      gl.uniform1f(GL.colLoc.light, 1.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, GL.dynTriBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dyn.tris), gl.DYNAMIC_DRAW);
      bindColorAttribs(GL.dynTriBuf);
      gl.drawArrays(gl.TRIANGLES, 0, dyn.tris.length / 10);
    }
    if (dyn.lines.length) {
      gl.uniform1f(GL.colLoc.light, 0.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, GL.dynLineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dyn.lines), gl.DYNAMIC_DRAW);
      bindColorAttribs(GL.dynLineBuf);
      gl.drawArrays(gl.LINES, 0, dyn.lines.length / 10);
    }
  }

  // -- Software 3D Perspective Painter's-Sorted Canvas3D Fallback --------
  function rgbaStr(r, g, b, a) {
    return 'rgba(' + Math.round(r * 255) + ',' + Math.round(g * 255) + ',' +
           Math.round(b * 255) + ',' + clamp(a, 0, 1).toFixed(3) + ')';
  }

  function shadeLit(nx, ny, nz) {
    return clamp(
      0.42 + 0.15 * nz +
      Math.max(0, nx * 0.42 - ny * 0.58 + nz * 0.70) * 0.58 +
      Math.max(0, -nx * 0.55 + ny * 0.55 + nz * 0.48) * 0.20,
      0.30, 1.25
    );
  }

  function renderCanvas3D(c, now) {
    c.clearRect(0, 0, W, H);
    // Bed polygon (near-plane clipped)
    var bedPoly = clipPolyNear([[0, 0, 0], [BED.x, 0, 0], [BED.x, BED.y, 0], [0, BED.y, 0]]);
    if (bedPoly) {
      c.fillStyle = '#0f172a';
      c.beginPath();
      c.moveTo(bedPoly[0].sx, bedPoly[0].sy);
      for (var bi0 = 1; bi0 < bedPoly.length; bi0++) c.lineTo(bedPoly[bi0].sx, bedPoly[bi0].sy);
      c.closePath();
      c.fill();
      c.strokeStyle = '#334155';
      c.lineWidth = 1.6;
      c.stroke();
    }

    // Adaptive PEI bed grid (near-plane clipped)
    var majorGridStep = (BED_GRID_STEP <= 10 || BED_GRID_STEP === 25 || BED_GRID_STEP === 50) ? 50 : BED_GRID_STEP * 5;
    c.lineWidth = 1;
    for (var xm = BED_GRID_STEP; xm < BED.x - 0.01; xm += BED_GRID_STEP) {
      var gsx = clipSegNear(xm, 0, 0.05, xm, BED.y, 0.05);
      if (!gsx) continue;
      c.strokeStyle = (Math.abs(xm % majorGridStep) < 0.01) ? 'rgba(100,116,139,0.5)' : 'rgba(51,65,85,0.28)';
      c.beginPath(); c.moveTo(gsx[0].sx, gsx[0].sy); c.lineTo(gsx[1].sx, gsx[1].sy); c.stroke();
    }
    for (var ym = BED_GRID_STEP; ym < BED.y - 0.01; ym += BED_GRID_STEP) {
      var gsy = clipSegNear(0, ym, 0.05, BED.x, ym, 0.05);
      if (!gsy) continue;
      c.strokeStyle = (Math.abs(ym % majorGridStep) < 0.01) ? 'rgba(100,116,139,0.5)' : 'rgba(51,65,85,0.28)';
      c.beginPath(); c.moveTo(gsy[0].sx, gsy[0].sy); c.lineTo(gsy[1].sx, gsy[1].sy); c.stroke();
    }

    // Usable bounds outline (near-plane clipped per edge)
    var uEdges = [
      [USABLE[0], USABLE[1], 0.1, USABLE[2], USABLE[1], 0.1],
      [USABLE[2], USABLE[1], 0.1, USABLE[2], USABLE[3], 0.1],
      [USABLE[2], USABLE[3], 0.1, USABLE[0], USABLE[3], 0.1],
      [USABLE[0], USABLE[3], 0.1, USABLE[0], USABLE[1], 0.1]
    ];
    c.strokeStyle = 'rgba(34,211,238,0.75)';
    c.lineWidth = 1.4;
    for (var ue = 0; ue < 4; ue++) {
      var uSeg = clipSegNear(uEdges[ue][0], uEdges[ue][1], uEdges[ue][2], uEdges[ue][3], uEdges[ue][4], uEdges[ue][5]);
      if (!uSeg) continue;
      c.beginPath(); c.moveTo(uSeg[0].sx, uSeg[0].sy); c.lineTo(uSeg[1].sx, uSeg[1].sy); c.stroke();
    }

    // Depth-sorted draw list (enclosure, ghost mesh, toolpath segments, dynamic gantry/toolhead/particles)
    var drawList = [];

    // CoreXY enclosure posts & top frame rails (depth-sorted in drawList!)
    var fCorners = [[0, 0], [BED.x, 0], [BED.x, BED.y], [0, BED.y]];
    for (var fc = 0; fc < 4; fc++) {
      var fNext = (fc + 1) % 4;
      var postSeg = clipSegNear(fCorners[fc][0], fCorners[fc][1], 0, fCorners[fc][0], fCorners[fc][1], BED.z);
      if (postSeg) {
        drawList.push({
          depth: (postSeg[0].w + postSeg[1].w) * 0.5, kind: 'seg',
          a: postSeg[0], b: postSeg[1], color: 'rgba(56,189,248,0.24)', w: 1.3
        });
      }
      var railSeg = clipSegNear(fCorners[fc][0], fCorners[fc][1], BED.z, fCorners[fNext][0], fCorners[fNext][1], BED.z);
      if (railSeg) {
        drawList.push({
          depth: (railSeg[0].w + railSeg[1].w) * 0.5, kind: 'seg',
          a: railSeg[0], b: railSeg[1], color: 'rgba(56,189,248,0.28)', w: 1.3
        });
      }
    }

    // Origin XYZ gizmo (depth-sorted)
    var axL = Math.min(48, Math.min(BED.x, BED.y) * 0.25);
    var giz = [
      [0, 0, 0.2, axL, 0, 0.2, '#fb7185'],
      [0, 0, 0.2, 0, axL, 0.2, '#34d399'],
      [0, 0, 0.2, 0, 0, axL, '#38bdf8']
    ];
    for (var gi = 0; gi < 3; gi++) {
      var gzSeg = clipSegNear(giz[gi][0], giz[gi][1], giz[gi][2], giz[gi][3], giz[gi][4], giz[gi][5]);
      if (gzSeg) {
        drawList.push({
          depth: (gzSeg[0].w + gzSeg[1].w) * 0.5, kind: 'seg',
          a: gzSeg[0], b: gzSeg[1], color: giz[gi][6], w: 2.0
        });
      }
    }

    // Ghost mesh with max-pooled stride, backface culling, lighting, and near clipping
    if (showGhost && GRID.length && GRID_MAX > 0) {
      var rows = GRID.length, cols = (GRID[0] && GRID[0].length) || 0;
      var stride = (rows * cols > 1600) ? 2 : 1;
      var cellW = BED.x / Math.max(1, cols), cellH = BED.y / Math.max(1, rows);
      var cw = cellW * stride, ch = cellH * stride;
      for (var gr = 0; gr < rows; gr += stride) {
        for (var gc = 0; gc < cols; gc += stride) {
          var hv = 0;
          for (var sr = gr; sr < Math.min(rows, gr + stride); sr++) {
            var grow = GRID[sr];
            if (!grow) continue;
            for (var sc = gc; sc < Math.min(cols, gc + stride); sc++) {
              var cv = num(grow[sc], 0);
              if (cv > hv) hv = cv;
            }
          }
          if (hv <= 0.05) continue;
          var hh = clamp(hv, 0.05, BED.z * 1.12);
          var gRGB = rampRGB01(Math.pow(hh / GRID_MAX, 0.62));
          var gx = gc * cellW, gy = gr * cellH;
          var gx1 = gx + cw, gy1 = gy + ch;
          var cxm = gx + cw * 0.5, cym = gy + ch * 0.5;
          var ghostFaces = [
            [[[gx, gy, hh], [gx1, gy, hh], [gx1, gy1, hh], [gx, gy1, hh]], 0, 0, 1, cxm, cym, hh],
            [[[gx, gy, 0], [gx1, gy, 0], [gx1, gy, hh], [gx, gy, hh]], 0, -1, 0, cxm, gy, hh * 0.5],
            [[[gx1, gy, 0], [gx1, gy1, 0], [gx1, gy1, hh], [gx1, gy, hh]], 1, 0, 0, gx1, cym, hh * 0.5],
            [[[gx1, gy1, 0], [gx, gy1, 0], [gx, gy1, hh], [gx1, gy1, hh]], 0, 1, 0, cxm, gy1, hh * 0.5],
            [[[gx, gy1, 0], [gx, gy, 0], [gx, gy, hh], [gx, gy1, hh]], -1, 0, 0, gx, cym, hh * 0.5]
          ];
          for (var gfi = 0; gfi < ghostFaces.length; gfi++) {
            var gf = ghostFaces[gfi];
            var dotEye = gf[1] * (CAM.ex - gf[4]) + gf[2] * (CAM.ey - gf[5]) + gf[3] * (CAM.ez - gf[6]);
            if (dotEye <= 0) continue;
            var qClip = clipPolyNear(gf[0]);
            if (!qClip) continue;
            var gShade = shadeLit(gf[1], gf[2], gf[3]);
            var wSum = 0;
            for (var wi = 0; wi < qClip.length; wi++) wSum += qClip[wi].w;
            drawList.push({
              depth: wSum / qClip.length, kind: 'poly', pts: qClip, stroke: false,
              color: rgbaStr(Math.min(1, gRGB[0] * gShade), Math.min(1, gRGB[1] * gShade), Math.min(1, gRGB[2] * gShade), 0.28)
            });
          }
        }
      }
    }

    // Static toolpath segments up to idx - 1 (active move idx rendered once via buildDynamicScene)
    var endIdx = Math.min(N - 1, idx);
    var segStep = (playing && endIdx > 2400) ? Math.ceil(endIdx / 2400) : 1;
    for (var si = 0; si < endIdx; si++) {
      var f = FR[si];
      if (si < endIdx - 60 && f.sev !== 'FAIL' && f.sev !== 'WARN' && f.sev !== 'SWAP' && (si % segStep !== 0)) continue;
      if (f.flw <= 0 && !showTravels && f.sev !== 'FAIL' && f.sev !== 'WARN' && f.sev !== 'SWAP') continue;
      var seg = clipSegmentToVisBox(f.x0, f.y0, f.z0, f.x1, f.y1, f.z1);
      var sClip = clipSegNear(seg[0][0], seg[0][1], seg[0][2], seg[1][0], seg[1][1], seg[1][2]);
      if (!sClip) continue;
      var midW = (sClip[0].w + sClip[1].w) * 0.5;
      var fRisk = f.sev === 'FAIL' ? 2 : ((f.sev === 'WARN' || f.sev === 'SWAP') ? 1 : 0);
      var rgb = f.flw > 0
        ? frameColorRGB(f, colorMode)
        : (fRisk >= 2 ? [0.96, 0.26, 0.38] : (fRisk === 1 ? [0.98, 0.75, 0.16] : [0.35, 0.72, 0.96]));
      var al = f.flw > 0 ? 0.92 : (fRisk > 0 ? 0.85 : 0.28);
      var lw = f.flw > 0 ? 1.7 : 1.0;
      drawList.push({ depth: midW, kind: 'seg', a: sClip[0], b: sClip[1], color: rgbaStr(rgb[0], rgb[1], rgb[2], al), w: lw });
    }

    var gCrash = now < gantryCrashUntil;
    var tCrash = now < toolheadCrashUntil;
    var anyFail = now < failUntil;

    var dyn = buildDynamicScene(now);
    for (var ti = 0; ti < dyn.tris.length; ti += 30) {
      var qClipT = clipPolyNear([
        [dyn.tris[ti], dyn.tris[ti + 1], dyn.tris[ti + 2]],
        [dyn.tris[ti + 10], dyn.tris[ti + 11], dyn.tris[ti + 12]],
        [dyn.tris[ti + 20], dyn.tris[ti + 21], dyn.tris[ti + 22]]
      ]);
      if (!qClipT) continue;
      var nx = dyn.tris[ti + 3], ny = dyn.tris[ti + 4], nz = dyn.tris[ti + 5];
      var r = dyn.tris[ti + 6], g = dyn.tris[ti + 7], b = dyn.tris[ti + 8], a = dyn.tris[ti + 9];
      var shade = shadeLit(nx, ny, nz);
      var twSum = 0;
      for (var twi = 0; twi < qClipT.length; twi++) twSum += qClipT[twi].w;
      drawList.push({
        depth: twSum / qClipT.length, kind: 'poly', pts: qClipT, stroke: true,
        color: rgbaStr(Math.min(1, r * shade), Math.min(1, g * shade), Math.min(1, b * shade), a)
      });
    }
    for (var li = 0; li < dyn.lines.length; li += 20) {
      var lClip = clipSegNear(
        dyn.lines[li], dyn.lines[li + 1], dyn.lines[li + 2],
        dyn.lines[li + 10], dyn.lines[li + 11], dyn.lines[li + 12]
      );
      if (!lClip) continue;
      drawList.push({
        depth: (lClip[0].w + lClip[1].w) * 0.5 - 0.5, kind: 'seg', a: lClip[0], b: lClip[1],
        color: rgbaStr(dyn.lines[li + 6], dyn.lines[li + 7], dyn.lines[li + 8], dyn.lines[li + 9]),
        w: (gCrash || tCrash || anyFail) ? 1.5 : 1.0
      });
    }

    drawList.sort(function (a, b) { return b.depth - a.depth; });
    for (var di = 0; di < drawList.length; di++) {
      var item = drawList[di];
      if (item.kind === 'seg') {
        c.strokeStyle = item.color;
        c.lineWidth = item.w;
        c.lineCap = 'round';
        c.beginPath(); c.moveTo(item.a.sx, item.a.sy); c.lineTo(item.b.sx, item.b.sy); c.stroke();
      } else if (item.kind === 'poly') {
        var pts = item.pts;
        c.fillStyle = item.color;
        c.beginPath();
        c.moveTo(pts[0].sx, pts[0].sy);
        for (var pi2 = 1; pi2 < pts.length; pi2++) c.lineTo(pts[pi2].sx, pts[pi2].sy);
        c.closePath();
        c.fill();
        if (item.stroke) {
          c.strokeStyle = item.color;
          c.lineWidth = 0.6;
          c.stroke();
        }
      }
    }
  }

  // -- 2D Overlay: Nozzy Mascot, Speech Bubbles, Axis Labels, OOB Beacon -
  function activeMood(now) {
    if (now < failUntil) {
      if (bonkCode && bonkCode.indexOf('FLOATING') >= 0) return { key: 'spag', label: 'SPAGHETTI @_@', cls: 'mood-spag' };
      return { key: 'bonk', label: 'BONK X_X', cls: 'mood-bonk' };
    }
    var c = String(CUR.code || '').toUpperCase();
    if (c.indexOf('FLOATING') >= 0) return { key: 'spag', label: 'SPAGHETTI @_@', cls: 'mood-spag' };
    if (CUR.sev === 'FAIL' || CUR.oob) return { key: 'bonk', label: 'BONK X_X', cls: 'mood-bonk' };
    if (CUR.sev === 'WARN' || c.indexOf('TIGHT') >= 0 || c.indexOf('WARP') >= 0 || c.indexOf('TIPOVER') >= 0) {
      return { key: 'sweat', label: 'SWEATY O_O', cls: 'mood-sweat' };
    }
    if (!playing && idx >= N - 1 && String(META.verdict || '').toUpperCase() === 'PASS') {
      return { key: 'win', label: 'VICTORY *_*', cls: 'mood-win' };
    }
    if (CUR.spd >= 180) return { key: 'zoom', label: 'ZOOMIES >u<', cls: 'mood-zoom' };
    return { key: 'happy', label: 'HAPPY ^_^', cls: 'mood-happy' };
  }

  function rr(c, x, y, w, h, r) {
    var rad = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
    c.beginPath();
    c.moveTo(x + rad, y);
    c.lineTo(x + w - rad, y);
    c.quadraticCurveTo(x + w, y, x + w, y + rad);
    c.lineTo(x + w, y + h - rad);
    c.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    c.lineTo(x + rad, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - rad);
    c.lineTo(x, y + rad);
    c.quadraticCurveTo(x, y, x + rad, y);
    c.closePath();
  }

  function drawNozzyOverlay(c, sx, sy, scale, mood, now) {
    var bob = REDUCED_MOTION ? 0 : Math.sin(now / 320) * 1.8;
    var hy = sy + bob;
    c.save();
    c.translate(sx, hy);
    c.scale(scale, scale);

    // Subtle visor backing halo + dark contrast rim
    var glowCol = mood.key === 'bonk' ? '#f43f5e' :
      (mood.key === 'spag' ? '#fb923c' :
      (mood.key === 'sweat' ? '#fbbf24' :
      (mood.key === 'win' ? '#34d399' : '#22d3ee')));
    c.globalAlpha = 0.28;
    c.fillStyle = glowCol;
    c.beginPath();
    c.arc(0, 0, 21, 0, Math.PI * 2);
    c.fill();
    c.globalAlpha = 0.72;
    c.fillStyle = '#020617';
    c.beginPath();
    c.arc(0, 0, 15.6, 0, Math.PI * 2);
    c.fill();
    c.globalAlpha = 1;

    // Spring bobble antenna
    var antSwing = REDUCED_MOTION ? 0 : Math.sin(now / 180) * (mood.key === 'zoom' ? 5 : 2.2);
    c.strokeStyle = '#94a3b8';
    c.lineWidth = 1.8;
    c.beginPath();
    c.moveTo(0, -13);
    c.quadraticCurveTo(antSwing * 0.5, -20, antSwing, -24);
    c.stroke();
    c.fillStyle = glowCol;
    c.beginPath();
    c.arc(antSwing, -25, 3.0, 0, Math.PI * 2);
    c.fill();

    // Zoomies wind lines
    if (mood.key === 'zoom' && !REDUCED_MOTION) {
      c.strokeStyle = 'rgba(253, 224, 71, 0.85)';
      c.lineWidth = 1.6;
      c.lineCap = 'round';
      for (var wl = -1; wl <= 1; wl++) {
        var wx0 = -18 - ((now * 0.08 + wl * 7) % 10);
        c.beginPath();
        c.moveTo(wx0, wl * 6);
        c.lineTo(wx0 - 12, wl * 6);
        c.stroke();
      }
    }

    // Round Nozzy face head
    var grad = c.createRadialGradient(-4, -5, 2, 0, 0, 15);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(1, '#cbd5e1');
    c.fillStyle = grad;
    c.beginPath();
    c.arc(0, 0, 13.5, 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = '#0f172a';
    c.lineWidth = 1.6;
    c.stroke();

    // Rosy cheeks
    c.fillStyle = 'rgba(251, 113, 133, 0.42)';
    c.beginPath(); c.arc(-7.5, 2.5, 2.4, 0, Math.PI * 2); c.fill();
    c.beginPath(); c.arc(7.5, 2.5, 2.4, 0, Math.PI * 2); c.fill();

    c.strokeStyle = '#0f172a';
    c.fillStyle = '#0f172a';
    c.lineWidth = 1.85;
    c.lineCap = 'round';

    if (mood.key === 'bonk') {
      [-5, 5].forEach(function (ox) {
        c.beginPath();
        c.moveTo(ox - 2.6, -4.4); c.lineTo(ox + 2.6, 0.6);
        c.moveTo(ox + 2.6, -4.4); c.lineTo(ox - 2.6, 0.6);
        c.stroke();
      });
      c.beginPath();
      c.moveTo(-4.2, 6.2);
      c.quadraticCurveTo(-2, 4.2, 0, 6.2);
      c.quadraticCurveTo(2, 8.2, 4.2, 6.2);
      c.stroke();
      if (!REDUCED_MOTION) {
        for (var st = 0; st < 3; st++) {
          var ang = now * 0.006 + (st * Math.PI * 2 / 3);
          c.fillStyle = '#fde047';
          c.beginPath();
          c.arc(Math.cos(ang) * 14, -18 + Math.sin(ang) * 3.5, 2.2, 0, Math.PI * 2);
          c.fill();
        }
      }
    } else if (mood.key === 'spag') {
      [-5, 5].forEach(function (ox) {
        c.beginPath();
        for (var a = 0; a < 14; a++) {
          var r = a * 0.25, th = a * 0.85 + (REDUCED_MOTION ? 0 : now * 0.008);
          var px = ox + Math.cos(th) * r, py = -2.2 + Math.sin(th) * r;
          if (a === 0) c.moveTo(px, py); else c.lineTo(px, py);
        }
        c.stroke();
      });
      c.beginPath();
      c.moveTo(-4, 6);
      c.bezierCurveTo(-1.5, 3.8, 1.5, 8.2, 4, 6);
      c.stroke();
    } else if (mood.key === 'sweat') {
      [-5, 5].forEach(function (ox) {
        c.fillStyle = '#ffffff';
        c.beginPath(); c.arc(ox, -2.0, 3.5, 0, Math.PI * 2); c.fill();
        c.strokeStyle = '#0f172a'; c.lineWidth = 1.1; c.stroke();
        c.fillStyle = '#0f172a';
        c.beginPath(); c.arc(ox, -2.0, 1.5, 0, Math.PI * 2); c.fill();
      });
      c.fillStyle = '#0f172a';
      c.beginPath(); c.arc(0, 6.0, 2.2, 0, Math.PI * 2); c.fill();
      var drop = REDUCED_MOTION ? 0.5 : (Math.sin(now / 230) + 1) / 2;
      c.fillStyle = 'rgba(56,189,248,0.95)';
      c.beginPath(); c.arc(11.8, -6 + drop * 6.5, 2.3, 0, Math.PI * 2); c.fill();
      c.beginPath();
      c.moveTo(11.8, -11.5 + drop * 6.5);
      c.lineTo(9.8, -6.5 + drop * 6.5);
      c.lineTo(13.8, -6.5 + drop * 6.5);
      c.closePath();
      c.fill();
    } else if (mood.key === 'zoom') {
      c.beginPath();
      c.moveTo(-7.2, -4.6); c.lineTo(-3.2, -2.4); c.lineTo(-7.2, -0.2);
      c.moveTo(7.2, -4.6); c.lineTo(3.2, -2.4); c.lineTo(7.2, -0.2);
      c.stroke();
      c.beginPath();
      c.arc(0, 3.4, 3.3, Math.PI * 0.12, Math.PI * 0.88);
      c.stroke();
    } else if (mood.key === 'win') {
      c.fillStyle = '#fbbf24';
      [-5, 5].forEach(function (ox) {
        c.beginPath();
        for (var k = 0; k < 8; k++) {
          var rad = (k % 2 === 0) ? 3.8 : 1.5;
          var ang = (k / 8) * Math.PI * 2;
          var px = ox + Math.cos(ang) * rad, py = -2.4 + Math.sin(ang) * rad;
          if (k === 0) c.moveTo(px, py); else c.lineTo(px, py);
        }
        c.closePath();
        c.fill();
      });
      c.beginPath();
      c.arc(0, 3.2, 4.2, Math.PI * 0.12, Math.PI * 0.88);
      c.stroke();
    } else {
      var blink = !REDUCED_MOTION && ((now % 3600) > 3420);
      if (blink) {
        c.beginPath();
        c.moveTo(-7, -2); c.lineTo(-3, -2);
        c.moveTo(3, -2); c.lineTo(7, -2);
        c.stroke();
      } else {
        c.beginPath(); c.arc(-5, -0.4, 3.1, Math.PI * 1.15, Math.PI * 1.85); c.stroke();
        c.beginPath(); c.arc(5, -0.4, 3.1, Math.PI * 1.15, Math.PI * 1.85); c.stroke();
      }
      c.beginPath();
      c.arc(0, 3.4, 3.6, Math.PI * 0.18, Math.PI * 0.82);
      c.stroke();
    }
    c.restore();
  }

  function drawRearVisorOverlay(c, sx, sy, scale, mood, now) {
    var bob = REDUCED_MOTION ? 0 : Math.sin(now / 320) * 1.4;
    var glowCol = mood.key === 'bonk' ? '#f43f5e' :
      (mood.key === 'spag' ? '#fb923c' :
      (mood.key === 'sweat' ? '#fbbf24' :
      (mood.key === 'win' ? '#34d399' : '#22d3ee')));
    c.save();
    c.translate(sx, sy + bob);
    c.scale(scale, scale);
    var antSwing = REDUCED_MOTION ? 0 : Math.sin(now / 180) * 2.2;
    c.strokeStyle = '#94a3b8';
    c.lineWidth = 1.6;
    c.beginPath();
    c.moveTo(0, -8);
    c.quadraticCurveTo(antSwing * 0.5, -15, antSwing, -19);
    c.stroke();
    c.fillStyle = glowCol;
    c.beginPath();
    c.arc(antSwing, -20, 2.8, 0, Math.PI * 2);
    c.fill();
    c.fillStyle = 'rgba(5, 8, 17, 0.88)';
    c.strokeStyle = glowCol;
    c.lineWidth = 1.5;
    rr(c, -16, -8, 32, 16, 6);
    c.fill();
    c.stroke();
    c.fillStyle = glowCol;
    c.font = '800 8px ui-monospace, SFMono-Regular, Menlo, monospace';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    var tag = mood.key === 'bonk' ? 'X_X' : (mood.key === 'spag' ? '@_@' : (mood.key === 'sweat' ? 'O_O' : (mood.key === 'win' ? '*_*' : '^_^')));
    c.fillText(tag, 0, 0.5);
    c.restore();
  }

  function bubbleText(code) {
    code = String(code || '').toUpperCase();
    if (code.indexOf('OUT_OF_BOUNDS') >= 0) return 'BOOM!';
    if (code.indexOf('FLOATING') >= 0) return 'SPAGHETTI!';
    if (code.indexOf('COLLISION_GANTRY') >= 0) return 'CRUNCH!';
    if (code.indexOf('COLLISION') >= 0) return 'BONK!';
    if (code.indexOf('TIGHT') >= 0) return 'whoa!';
    return 'BONK!';
  }

  function drawBubble(c, x, y, now) {
    if (!bubble) return null;
    var elapsed = now - bubble.born;
    var stayPinned = bubble.pinned && !playing && (CUR.sev === 'FAIL' || CUR.sev === 'WARN');
    var age = elapsed / 1500;
    if (!stayPinned && age >= 1) { bubble = null; return null; }
    var alpha = age < 0.12 ? age / 0.12 : ((!stayPinned && age > 0.75) ? (1 - age) / 0.25 : 1);
    var pop = (!REDUCED_MOTION && age < 0.18) ? 0.72 + age / 0.18 * 0.28 : 1;
    c.save();
    c.globalAlpha = clamp(alpha, 0, 1);
    c.font = '800 14px -apple-system, "Segoe UI", Roboto, Arial, sans-serif';
    var tw = c.measureText(bubble.text).width;
    var bw = tw + 22, bh = 28;
    var bx = clamp(x - bw / 2, 8, W - bw - 8);
    var by = clamp(y - 58, 46, H - bh - 16);
    var tailX = clamp(x, bx + 12, bx + bw - 12);
    c.translate(tailX, by + bh / 2);
    c.scale(pop, pop);
    c.translate(-tailX, -(by + bh / 2));
    c.fillStyle = bubble.bg || '#fef3c7';
    c.strokeStyle = bubble.stroke || '#f59e0b';
    c.lineWidth = 2;
    rr(c, bx, by, bw, bh, 10);
    c.fill();
    c.stroke();
    c.beginPath();
    c.moveTo(tailX - 6, by + bh);
    c.lineTo(tailX, by + bh + 8);
    c.lineTo(tailX + 6, by + bh);
    c.closePath();
    c.fill();
    c.stroke();
    c.fillStyle = bubble.fg || '#7c2d12';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(bubble.text, bx + bw / 2, by + bh / 2 + 1);
    c.restore();
    return { x: bx, y: by, w: bw, h: bh + 8 };
  }

  function rectOverlapArea(a, b, pad) {
    if (!b) return 0;
    var p = pad || 0;
    var x0 = Math.max(a.x, b.x - p), x1 = Math.min(a.x + a.w, b.x + b.w + p);
    var y0 = Math.max(a.y, b.y - p), y1 = Math.min(a.y + a.h, b.y + b.h + p);
    return (x1 > x0 && y1 > y0) ? (x1 - x0) * (y1 - y0) : 0;
  }

  function drawOobBeacon(c, now, bubbleRect, nozzyRect) {
    if (!CUR.oob) return;
    var ex = clamp(CUR.rawX, 0, BED.x);
    var ey = clamp(CUR.rawY, 0, BED.y);
    var ez = clamp(CUR.rawZ, 0, BED.z);
    var edgeP = projectPoint(ex, ey, ez);
    var farP = projectPoint(CUR.x, CUR.y, CUR.z);
    var bx = edgeP.visible ? clamp(edgeP.sx, 48, W - 48) : W * 0.5;
    var by = edgeP.visible ? clamp(edgeP.sy, 56, H - 34) : H * 0.5;
    var ang = farP.visible ? Math.atan2(farP.sy - by, farP.sx - bx) : -Math.PI / 4;
    if (Math.hypot((farP.sx || 0) - bx, (farP.sy || 0) - by) < 3) {
      ang = Math.atan2(-(CUR.rawY - BED.y * 0.5), CUR.rawX - BED.x * 0.5);
    }
    var pulse = REDUCED_MOTION ? 1 : (0.78 + 0.22 * Math.sin(now * 0.015));
    c.save();
    c.globalAlpha = pulse;
    c.translate(bx, by);
    c.save();
    c.rotate(ang);
    c.fillStyle = '#f43f5e';
    c.strokeStyle = '#fff1f2';
    c.lineWidth = 1.5;
    c.beginPath();
    c.moveTo(22, 0);
    c.lineTo(4, -9);
    c.lineTo(8, -3);
    c.lineTo(-10, -3);
    c.lineTo(-10, 3);
    c.lineTo(8, 3);
    c.lineTo(4, 9);
    c.closePath();
    c.fill();
    c.stroke();
    c.restore();

    c.font = '800 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    var lbl = 'OUT OF BOUNDS!';
    var lw = c.measureText(lbl).width + 16, lh = 22;
    var defX = clamp(-lw / 2, -bx + 8, W - bx - lw - 8);
    var arrowBox = { x: bx - 18, y: by - 18, w: 36, h: 36 };
    var cands = [
      [defX, (by < 90) ? 24 : -42],
      [defX, (by < 90) ? -42 : 24],
      [-lw - 24, -11],
      [26, -11],
      [defX, 48],
      [defX, -66],
      [defX, 72]
    ];
    var lx = defX, ly = (by < 90) ? 24 : -42, bestScore = 1e12;
    for (var ci = 0; ci < cands.length; ci++) {
      var sx = clamp(bx + cands[ci][0], 8, Math.max(8, W - lw - 8));
      var sy = clamp(by + cands[ci][1], 48, Math.max(48, H - lh - 30));
      var box = { x: sx, y: sy, w: lw, h: lh };
      var score = rectOverlapArea(box, bubbleRect, 6) +
                  0.6 * rectOverlapArea(box, nozzyRect, 6) +
                  0.25 * rectOverlapArea(box, arrowBox, 2);
      if (score < bestScore) {
        bestScore = score;
        lx = sx - bx;
        ly = sy - by;
        if (score <= 0) break;
      }
    }
    c.fillStyle = 'rgba(136, 19, 55, 0.92)';
    c.strokeStyle = '#fb7185';
    c.lineWidth = 1.5;
    rr(c, lx, ly, lw, lh, 6);
    c.fill();
    c.stroke();
    c.fillStyle = '#fff1f2';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(lbl, lx + lw / 2, ly + 11);
    c.restore();
  }

  function drawOverlay(now) {
    var c = bedCtx;
    c.setTransform(EFF_DPR_X, 0, 0, EFF_DPR_Y, 0, 0);
    if (rendererMode === 'webgl') {
      c.clearRect(0, 0, W, H);
    } else {
      renderCanvas3D(c, now);
    }

    // Axis tip labels
    var axL = Math.min(48, Math.min(BED.x, BED.y) * 0.25) + 8;
    var axes = [
      ['X', axL, 0, 1, '#fb7185'],
      ['Y', 0, axL, 1, '#34d399'],
      ['Z', 0, 0, axL, '#38bdf8']
    ];
    c.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    for (var ai = 0; ai < axes.length; ai++) {
      var ap = projectPoint(axes[ai][1], axes[ai][2], axes[ai][3]);
      if (ap.visible) {
        c.fillStyle = axes[ai][4];
        c.fillText(axes[ai][0], ap.sx, ap.sy);
      }
    }

    // Projected Nozzy Mascot pinned on carriage front face (or rear visor badge when orbited behind +Y)
    var dzFace = CARRIAGE_SPEC.faceDz;
    var fromBehind = (CAM.preset !== 'top' && CAM.pitch < 1.18 && Math.sin(CAM.yaw) > 0.18);
    var yOff = fromBehind ? CARRIAGE_SPEC.backY : -CARRIAGE_SPEC.frontY;
    var fwx = CUR.x + dzFace * SPRING.tiltY;
    var fwy = CUR.y + yOff - dzFace * SPRING.tiltX;
    var fwz = CUR.z + SPRING.recoilZ + dzFace - yOff * SPRING.tiltX;
    var faceP = projectPoint(fwx, fwy, fwz);
    var tipP = projectPoint(CUR.x, CUR.y, CUR.z + SPRING.recoilZ);
    var mood = activeMood(now);
    var bubbleRect = null;
    var nozzyRect = null;
    if (faceP.visible) {
      var vpScale = clamp(H / 520, 0.85, 1.35);
      var nScale = clamp((360 / Math.max(80, faceP.w)) * vpScale, 0.95, 2.2);
      nozzyRect = {
        x: faceP.sx - 18 * nScale,
        y: faceP.sy - 20 * nScale,
        w: 36 * nScale,
        h: 38 * nScale
      };
      if (tipP.visible && Math.hypot(faceP.sx - tipP.sx, faceP.sy - tipP.sy) > 8) {
        c.strokeStyle = 'rgba(34,211,238,0.45)';
        c.lineWidth = 1.2;
        c.beginPath();
        c.moveTo(faceP.sx, faceP.sy + 10 * nScale);
        c.lineTo(tipP.sx, tipP.sy);
        c.stroke();
      }
      if (fromBehind) {
        drawRearVisorOverlay(c, faceP.sx, faceP.sy, nScale, mood, now);
      } else {
        drawNozzyOverlay(c, faceP.sx, faceP.sy, nScale, mood, now);
      }
      bubbleRect = drawBubble(c, faceP.sx, faceP.sy - 14 * nScale, now);
    }

    drawOobBeacon(c, now, bubbleRect, nozzyRect);
  }

  // -- 3D Particles ------------------------------------------------------
  function spawnSparks3D(x, y, z, count, colors, longLife) {
    var cap = REDUCED_MOTION ? Math.min(4, count) : count;
    for (var i = 0; i < cap; i++) {
      if (sparks.length >= 160) break;
      var ang = Math.random() * Math.PI * 2;
      var spd = 28 + Math.random() * 76;
      var lifeDur = longLife ? (1.05 + Math.random() * 0.75) : (0.65 + Math.random() * 0.65);
      sparks.push({
        x: x, y: y, z: Math.max(0.5, z),
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd,
        vz: 22 + Math.random() * 62,
        life: lifeDur,
        max: lifeDur,
        size: 0.8 + Math.random() * 1.0,
        rgb: colors[Math.floor(Math.random() * colors.length)]
      });
    }
  }

  function spawnSpaghetti3D(x, y, z) {
    var count = REDUCED_MOTION ? 1 : 4;
    for (var s = 0; s < count; s++) {
      if (noodles.length >= 42) break;
      var pts = [];
      var ang0 = Math.random() * Math.PI * 2;
      var driftSpd = 12 + Math.random() * 24;
      var vx = Math.cos(ang0) * driftSpd;
      var vy = Math.sin(ang0) * driftSpd;
      var phase = Math.random() * Math.PI * 2;
      var curZ = Math.max(2.0, z + 2.0);
      for (var k = 0; k < 10; k++) {
        var frac = k / 9;
        var ang = phase + frac * Math.PI * 5;
        var rad = 2.0 + frac * 5.2;
        pts.push([
          x + vx * frac * 0.45 + Math.cos(ang) * rad,
          y + vy * frac * 0.45 + Math.sin(ang) * rad,
          Math.max(0.35, curZ - frac * Math.min(curZ - 0.35, 11))
        ]);
      }
      noodles.push({
        pts: pts,
        vx: vx * 0.65,
        vy: vy * 0.65,
        vz: -20,
        life: 2.3 + Math.random() * 1.0,
        max: 3.3,
        rgb: Math.random() < 0.5 ? [0.98, 0.48, 0.22] : [0.94, 0.35, 0.82]
      });
    }
  }

  function spawnConfetti3D(x, y, z) {
    var palette = [
      [0.13, 0.83, 0.93], [0.98, 0.75, 0.14], [0.20, 0.83, 0.60],
      [0.98, 0.44, 0.52], [0.65, 0.55, 0.98], [0.99, 0.88, 0.28]
    ];
    var cap = REDUCED_MOTION ? 12 : 42;
    for (var i = 0; i < cap; i++) {
      if (confetti.length >= 200) break;
      var ang = Math.random() * Math.PI * 2;
      var spd = 18 + Math.random() * 58;
      confetti.push({
        x: x, y: y, z: Math.max(4, z + 6),
        vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, vz: 25 + Math.random() * 52,
        spin: Math.random() * Math.PI * 2,
        life: 1.8 + Math.random() * 1.2,
        max: 3.0,
        size: 1.4 + Math.random() * 1.2,
        rgb: palette[i % palette.length]
      });
    }
  }

  function updateParticles(dt) {
    var i;
    for (i = sparks.length - 1; i >= 0; i--) {
      var s = sparks[i];
      s.x += s.vx * dt; s.y += s.vy * dt; s.z += s.vz * dt;
      s.vz -= 115 * dt;
      if (s.z < 0.2) { s.z = 0.2; s.vz = Math.abs(s.vz) * 0.44; s.vx *= 0.76; s.vy *= 0.76; }
      s.life -= dt;
      if (s.life <= 0) sparks.splice(i, 1);
    }
    for (i = noodles.length - 1; i >= 0; i--) {
      var nd = noodles[i];
      var onBed = true;
      for (var k = 0; k < nd.pts.length; k++) {
        var pt = nd.pts[k];
        if (pt[2] > 0.36) {
          onBed = false;
          pt[0] += nd.vx * dt;
          pt[1] += nd.vy * dt;
          pt[2] = Math.max(0.35, pt[2] + nd.vz * dt * 0.65);
        } else {
          pt[0] += nd.vx * dt * 0.12;
          pt[1] += nd.vy * dt * 0.12;
        }
      }
      nd.vx *= (onBed ? 0.84 : 0.97);
      nd.vy *= (onBed ? 0.84 : 0.97);
      nd.life -= dt;
      if (nd.life <= 0) noodles.splice(i, 1);
    }
    for (i = confetti.length - 1; i >= 0; i--) {
      var cf = confetti[i];
      cf.x += cf.vx * dt; cf.y += cf.vy * dt; cf.z += cf.vz * dt;
      cf.vz -= 42 * dt;
      cf.vx *= 0.985; cf.vy *= 0.985;
      cf.spin += dt * 7;
      if (cf.z < 0.25) { cf.z = 0.25; cf.vz = 0; cf.vx *= 0.6; cf.vy *= 0.6; }
      cf.life -= dt;
      if (cf.life <= 0) confetti.splice(i, 1);
    }
  }

  // -- Procedural Web Audio SFX (muted by default) -----------------------
  var AUDIO = { ctx: null, stepOsc: null, stepGain: null, noiseGain: null };

  function ensureAudio() {
    if (AUDIO.ctx) {
      if (AUDIO.ctx.state === 'suspended') {
        try { AUDIO.ctx.resume(); } catch (e) { /* ignore */ }
      }
      return true;
    }
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return false;
    try {
      var actx = new AC();
      var osc = actx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.value = 110;
      var oGain = actx.createGain();
      oGain.gain.value = 0;
      osc.connect(oGain);
      oGain.connect(actx.destination);
      osc.start();

      // Filtered noise buffer for soft extrusion hiss
      var bufLen = actx.sampleRate;
      var nBuf = actx.createBuffer(1, bufLen, actx.sampleRate);
      var ch = nBuf.getChannelData(0);
      for (var i = 0; i < bufLen; i++) ch[i] = Math.random() * 2 - 1;
      var src = actx.createBufferSource();
      src.buffer = nBuf;
      src.loop = true;
      var filt = actx.createBiquadFilter();
      filt.type = 'bandpass';
      filt.frequency.value = 1800;
      filt.Q.value = 1.4;
      var nGain = actx.createGain();
      nGain.gain.value = 0;
      src.connect(filt);
      filt.connect(nGain);
      nGain.connect(actx.destination);
      src.start();

      AUDIO.ctx = actx;
      AUDIO.stepOsc = osc;
      AUDIO.stepGain = oGain;
      AUDIO.noiseGain = nGain;
      return true;
    } catch (err) {
      return false;
    }
  }

  function updateContinuousSFX() {
    if (!AUDIO.ctx || !AUDIO.stepGain || !AUDIO.noiseGain) return;
    var t = AUDIO.ctx.currentTime;
    if (!sfxEnabled || !playing) {
      AUDIO.stepGain.gain.setTargetAtTime(0, t, 0.04);
      AUDIO.noiseGain.gain.setTargetAtTime(0, t, 0.04);
      return;
    }
    var spd = clamp(CUR.spd || 0, 0, 500);
    var freq = 85 + spd * 0.55;
    AUDIO.stepOsc.frequency.setTargetAtTime(freq, t, 0.04);
    AUDIO.stepGain.gain.setTargetAtTime(spd > 2 ? 0.018 : 0.004, t, 0.04);
    AUDIO.noiseGain.gain.setTargetAtTime(CUR.flw > 0 ? 0.014 : 0, t, 0.04);
  }

  function playSFXEvent(kind) {
    if (!sfxEnabled || !ensureAudio() || !AUDIO.ctx) return;
    var actx = AUDIO.ctx, t = actx.currentTime;
    if (kind === 'bonk') {
      var osc = actx.createOscillator();
      var g = actx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(210, t);
      osc.frequency.exponentialRampToValueAtTime(52, t + 0.24);
      g.gain.setValueAtTime(0.11, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
      osc.connect(g); g.connect(actx.destination);
      osc.start(t); osc.stop(t + 0.27);
    } else if (kind === 'spaghetti') {
      var o2 = actx.createOscillator();
      var g2 = actx.createGain();
      o2.type = 'sine';
      o2.frequency.setValueAtTime(340, t);
      o2.frequency.linearRampToValueAtTime(560, t + 0.12);
      o2.frequency.linearRampToValueAtTime(290, t + 0.25);
      g2.gain.setValueAtTime(0.07, t);
      g2.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
      o2.connect(g2); g2.connect(actx.destination);
      o2.start(t); o2.stop(t + 0.27);
    } else if (kind === 'victory') {
      var notes = [523.25, 659.25, 783.99, 1046.5];
      for (var i = 0; i < notes.length; i++) {
        var o3 = actx.createOscillator();
        var g3 = actx.createGain();
        o3.type = 'triangle';
        o3.frequency.setValueAtTime(notes[i], t + i * 0.08);
        g3.gain.setValueAtTime(0.07, t + i * 0.08);
        g3.gain.exponentialRampToValueAtTime(0.001, t + i * 0.08 + 0.34);
        o3.connect(g3); g3.connect(actx.destination);
        o3.start(t + i * 0.08); o3.stop(t + i * 0.08 + 0.35);
      }
    }
  }

  // -- Z Tower -----------------------------------------------------------
  function drawTower() {
    var tw = towerCv.clientWidth || 0;
    var th = towerCv.clientHeight || 0;
    if (tw <= 0 || th <= 0 || towerCv.width <= 0 || towerCv.height <= 0) return;
    var tDprX = towerCv.width / tw;
    var tDprY = towerCv.height / th;
    towerCtx.setTransform(tDprX, 0, 0, tDprY, 0, 0);
    towerCtx.clearRect(0, 0, tw, th);
    var c = towerCtx;
    var top = 14, bot = th - 14;
    var maxZ = Math.max(1, PART.maxZ || 1);
    var curZ = clamp(CUR.z || 0, 0, maxZ);
    var frac = clamp(curZ / maxZ, 0, 1);
    var y = bot - frac * (bot - top);

    c.fillStyle = '#080e1c';
    rr(c, tw / 2 - 9, top, 18, bot - top, 9);
    c.fill();

    var grad = c.createLinearGradient(0, bot, 0, top);
    grad.addColorStop(0, '#0891b2');
    grad.addColorStop(0.6, '#22d3ee');
    grad.addColorStop(1, '#f59e0b');
    c.fillStyle = grad;
    rr(c, tw / 2 - 6, y, 12, Math.max(2, bot - y), 6);
    c.fill();

    // Finding elevation markers on Z Tower
    for (var fi = 0; fi < FIND.length; fi++) {
      var fn = FIND[fi];
      if (!fn.hasCoords && fn.z <= 0) continue;
      var ff = clamp(num(fn.z, 0) / maxZ, 0, 1);
      var fy = bot - ff * (bot - top);
      c.strokeStyle = fn.severity === 'FAIL' ? '#f43f5e' : '#f59e0b';
      c.lineWidth = 2;
      c.beginPath(); c.moveTo(tw / 2 - 14, fy); c.lineTo(tw / 2 - 9, fy); c.stroke();
    }

    c.strokeStyle = 'rgba(148,163,184,0.28)';
    c.lineWidth = 1;
    for (var t = 0; t <= 8; t++) {
      var ty = top + (bot - top) * (t / 8);
      c.beginPath(); c.moveTo(tw / 2 + 10, ty); c.lineTo(tw / 2 + 15, ty); c.stroke();
    }

    c.fillStyle = '#e2e8f0';
    c.beginPath();
    c.moveTo(tw / 2 + 14, y);
    c.lineTo(tw / 2 + 23, y - 4.5);
    c.lineTo(tw / 2 + 23, y + 4.5);
    c.closePath();
    c.fill();

    c.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillStyle = '#94a3b8';
    c.fillText('L ' + (CUR.l | 0), 6, top + 2);
    c.fillStyle = '#64748b';
    c.fillText(curZ.toFixed(1), 6, clamp(y, top + 14, bot));
    c.textAlign = 'center';
    c.fillStyle = '#475569';
    c.fillText('Z', tw / 2, top - 6);
  }

  // -- HUD, Log, Findings ------------------------------------------------
  function fmtCoord(v) {
    var n = num(v, 0);
    if (Math.abs(n) >= 10000) return n.toExponential(1);
    return n.toFixed(1);
  }
  function fmtDur(sec) {
    var s = Math.max(0, Math.round(num(sec, 0)));
    if (s < 60) return s + 's';
    var m = Math.floor(s / 60), rem = s % 60;
    if (m < 60) return m + 'm ' + rem + 's';
    return Math.floor(m / 60) + 'h ' + (m % 60) + 'm';
  }

  function updateHud(now) {
    hudLayer.textContent = String(CUR.l | 0);
    hudX.textContent = fmtCoord(CUR.rawX);
    hudY.textContent = fmtCoord(CUR.rawY);
    var rz = num(CUR.rawZ, 0);
    hudZ.textContent = Math.abs(rz) >= 10000 ? rz.toExponential(1) : rz.toFixed(2);
    hudSpeed.textContent = num(CUR.spd, 0).toFixed(0);
    hudFlow.textContent = num(CUR.flw, 0).toFixed(2);
    var clear = META.clearance;
    var clearNum = Number(clear);
    hudClear.textContent = (clear === undefined || clear === null || !Number.isFinite(clearNum)) ? '-' : clearNum.toFixed(1);
    hudEst.textContent = fmtDur(META.estimated || 0);

    var mood = activeMood(now);
    hudMood.textContent = mood.label;
    hudMood.className = mood.cls;
    timeLabel.textContent = num(CUR.t, 0).toFixed(1) + 's / ' + num(META.estimated, 0).toFixed(0) + 's';
  }

  function logEvent(kind, text) {
    var row = document.createElement('div');
    row.className = 'log-row ' + kind;
    var badge = document.createElement('span');
    badge.className = 'log-badge';
    badge.textContent = kind.toUpperCase();
    var msg = document.createElement('span');
    msg.textContent = text;
    row.appendChild(badge);
    row.appendChild(msg);
    logEl.appendChild(row);
    while (logEl.children.length > 220) logEl.removeChild(logEl.firstChild);
    logEl.scrollTop = logEl.scrollHeight;
  }

  function clearChildren(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function buildFindings() {
    clearChildren(findEl);
    document.getElementById('fcount').textContent = FIND.length ? '(' + FIND.length + ')' : '';
    if (!FIND.length) {
      var empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = 'No findings. Clean extrusion all the way.';
      findEl.appendChild(empty);
      return;
    }
    FIND.forEach(function (f, index) {
      var sev = (f.severity || 'INFO').toUpperCase();
      var cls = sev === 'FAIL' ? 'fail' : (sev === 'WARN' ? 'warn' : (sev === 'SWAP' ? 'swap' : 'info'));
      var card = document.createElement('div');
      card.className = 'card ' + cls;
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', '0');
      card.dataset.index = String(index);

      var head = document.createElement('div');
      var code = document.createElement('span');
      code.className = 'code';
      code.textContent = f.code || sev;
      var where = document.createElement('span');
      where.className = 'where';
      where.textContent = 'L' + (f.layer | 0) +
        (f.hasCoords ? '  X' + Number(f.x).toFixed(0) + '  Y' + Number(f.y).toFixed(0) : '');
      head.appendChild(code);
      head.appendChild(where);
      card.appendChild(head);

      if (f.message) {
        var msg = document.createElement('div');
        msg.className = 'msg';
        msg.textContent = f.message;
        card.appendChild(msg);
      }
      if (f.suggestion) {
        var fix = document.createElement('div');
        fix.className = 'fix';
        fix.textContent = f.suggestion;
        card.appendChild(fix);
      }

      card.addEventListener('click', function () { seekToFinding(f); });
      card.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); seekToFinding(f); }
      });
      findEl.appendChild(card);
    });
  }

  function markActiveCard(code, layer) {
    var cards = findEl.querySelectorAll('.card');
    for (var i = 0; i < cards.length; i++) cards[i].classList.remove('active');
    for (var j = 0; j < FIND.length; j++) {
      if (FIND[j].code === code && FIND[j].layer === layer && cards[j]) {
        cards[j].classList.add('active');
        break;
      }
    }
  }

  // -- Playback & Collision Events ---------------------------------------
  function updateCurPose(dt) {
    var a = FR[idx] || { x0: BED.x * 0.5, y0: BED.y * 0.5, z0: 0, x1: BED.x * 0.5, y1: BED.y * 0.5, z1: 0, l: 0, t: 0, spd: 0, flw: 0, tr: 0, sev: null, code: null };
    var f = playing ? clamp(acc, 0, 1) : 1.0;
    var rawX = lerp(a.x0, a.x1, f);
    var rawY = lerp(a.y0, a.y1, f);
    var rawZ = lerp(a.z0, a.z1, f);
    var vis = clampVisPoint(rawX, rawY, rawZ);

    var prevX = CUR.x, prevY = CUR.y;
    CUR.rawX = rawX; CUR.rawY = rawY; CUR.rawZ = rawZ;
    CUR.x = vis[0]; CUR.y = vis[1]; CUR.z = vis[2];
    CUR.l = a.l; CUR.t = a.t; CUR.spd = a.spd; CUR.flw = a.flw;
    CUR.tr = a.tr; CUR.sev = a.sev; CUR.code = a.code;
    CUR.oob = isPointOOB(rawX, rawY, rawZ) || String(a.code || '').toUpperCase() === 'OUT_OF_BOUNDS';

    // Spring lean & recoil
    var invDt = dt > 0.001 ? (1 / dt) : 60;
    var vx = clamp((CUR.x - prevX) * invDt, -400, 400);
    var vy = clamp((CUR.y - prevY) * invDt, -400, 400);
    var targetTiltY = REDUCED_MOTION ? 0 : clamp(-vx * 0.00028, -0.09, 0.09);
    var targetTiltX = REDUCED_MOTION ? 0 : clamp(vy * 0.00028, -0.09, 0.09);
    SPRING.tiltX = lerp(SPRING.tiltX, targetTiltX, Math.min(1, dt * 14));
    SPRING.tiltY = lerp(SPRING.tiltY, targetTiltY, Math.min(1, dt * 14));
    SPRING.velZ += (-SPRING.recoilZ * 180 - SPRING.velZ * 14) * dt;
    SPRING.recoilZ = clamp(SPRING.recoilZ + SPRING.velZ * dt, -3, 6);
  }

  function maybeVictory(now) {
    if (!victoryFired && N > 0 && idx >= N - 1 && String(META.verdict || '').toUpperCase() === 'PASS') {
      victoryFired = true;
      spawnConfetti3D(CUR.x, CUR.y, CUR.z);
      playSFXEvent('victory');
      bubble = {
        text: 'CLEAN! *_*', born: now, pinned: false,
        bg: '#ecfdf5', stroke: '#34d399', fg: '#065f46'
      };
      logEvent('info', 'Print complete! Clean PASS celebration.');
    }
  }

  function setPlaying(value) {
    var want = !!value;
    if (want && N <= 1) {
      playing = false;
      playBtn.textContent = 'Play';
      playBtn.classList.remove('primary');
      updateContinuousSFX();
      if (N === 1) {
        var now = performance.now();
        lastFailIdx = -1;
        lastWarnCode = null;
        onEnter(0, now);
        maybeVictory(now);
      }
      return;
    }
    playing = want;
    if (!playing) replayTarget = -1;
    playBtn.textContent = playing ? 'Pause' : 'Play';
    playBtn.classList.toggle('primary', playing);
    updateContinuousSFX();
  }

  function seek(i, triggerEntry) {
    idx = clamp(i | 0, 0, Math.max(0, N - 1));
    acc = 0;
    bubble = null;
    failUntil = 0;
    warnUntil = 0;
    gantryCrashUntil = 0;
    toolheadCrashUntil = 0;
    crashRing = null;
    replayTarget = -1;
    lastFailIdx = -1;
    lastWarnCode = null;
    victoryFired = false;
    SPRING.recoilZ = 0; SPRING.velZ = 0;
    scrub.value = String(idx);
    frameLabel.textContent = 'frame ' + idx + ' / ' + Math.max(0, N - 1);
    updateCurPose(0.016);
    var now = performance.now();
    if (triggerEntry && N > 0) {
      onEnter(idx, now);
    } else if (CUR.sev === 'FAIL' || CUR.sev === 'WARN') {
      markActiveCard(CUR.code, CUR.l);
    }
    updateHud(now);
  }

  function triggerFail(frame, now, longBurst) {
    var code = String(frame.code || 'FAIL').toUpperCase();
    bonkCode = code;
    failUntil = now + 1600;
    shakeUntil = now + 440;
    if (code.indexOf('GANTRY') >= 0) gantryCrashUntil = now + 1800;
    if (code.indexOf('TOOLHEAD') >= 0 || code.indexOf('COLLISION') >= 0) toolheadCrashUntil = now + 1800;

    if (!REDUCED_MOTION) {
      SPRING.velZ += 28;
    }

    var vis = clampVisPoint(frame.x1, frame.y1, frame.z1);
    var isSpag = code.indexOf('FLOATING') >= 0;
    crashRing = {
      x: vis[0], y: vis[1], z: Math.max(0.2, vis[2] + 0.2),
      until: now + 1250, dur: 1250,
      rgb: isSpag ? [0.98, 0.56, 0.18] : [0.98, 0.26, 0.38]
    };

    // Decouple particles & SFX from bubble cooldown so back-to-back crashes never lose VFX
    if (isSpag) {
      spawnSpaghetti3D(vis[0], vis[1], vis[2]);
    } else {
      spawnSparks3D(vis[0], vis[1], vis[2], longBurst ? 28 : 22,
        [[1.0, 0.78, 0.16], [0.98, 0.25, 0.37], [1.0, 0.95, 0.72]], !!longBurst);
    }
    if (now - lastSfxEmit > 75) {
      lastSfxEmit = now;
      playSFXEvent(isSpag ? 'spaghetti' : 'bonk');
    }
    if (now - lastBubbleEmit > 260 || !bubble || bubble.sev !== 'FAIL') {
      lastBubbleEmit = now;
      bubble = {
        text: bubbleText(code),
        born: now,
        pinned: !playing || !!longBurst,
        sev: 'FAIL',
        bg: isSpag ? '#fff7ed' : '#fef2f2',
        stroke: isSpag ? '#fb923c' : '#f43f5e',
        fg: isSpag ? '#7c2d12' : '#881337'
      };
    }
    if (autoslow && playing) slowUntil = now + 1600;
    logEvent('fail', '[' + code + '] layer ' + (frame.l | 0) +
      ' at X' + fmtCoord(frame.x1) + ' Y' + fmtCoord(frame.y1));
    markActiveCard(frame.code, frame.l);
    updateHud(now);
  }

  function triggerWarn(frame, now, longBurst) {
    var code = String(frame.code || 'WARN').toUpperCase();
    warnUntil = now + 1300;
    var vis = clampVisPoint(frame.x1, frame.y1, frame.z1);
    crashRing = {
      x: vis[0], y: vis[1], z: Math.max(0.2, vis[2] + 0.2),
      until: now + 1000, dur: 1000,
      rgb: [0.98, 0.75, 0.16]
    };
    spawnSparks3D(vis[0], vis[1], vis[2], longBurst ? 14 : 8,
      [[0.98, 0.75, 0.16], [1.0, 0.92, 0.45]], !!longBurst);
    if (now - lastBubbleEmit > 260 || !bubble) {
      lastBubbleEmit = now;
      bubble = {
        text: bubbleText(code),
        born: now,
        pinned: !playing || !!longBurst,
        sev: 'WARN',
        bg: '#fefce8',
        stroke: '#f59e0b',
        fg: '#78350f'
      };
    }
    logEvent('warn', '[' + code + '] layer ' + (frame.l | 0));
    markActiveCard(frame.code, frame.l);
    updateHud(now);
  }

  function onEnter(i, now) {
    var frame = FR[i];
    if (!frame) return;
    if (frame.sev === 'FAIL' && lastFailIdx !== i) {
      lastFailIdx = i;
      triggerFail(frame, now, false);
    } else if (frame.sev === 'WARN' && frame.code !== lastWarnCode) {
      lastWarnCode = frame.code;
      logEvent('warn', '[' + (frame.code || 'WARN') + '] layer ' + (frame.l | 0));
      markActiveCard(frame.code, frame.l);
    } else if (frame.spd >= 180 && now - lastSparkEmit > 90 && !REDUCED_MOTION) {
      lastSparkEmit = now;
      var sv = clampVisPoint(frame.x1, frame.y1, frame.z1);
      spawnSparks3D(sv[0], sv[1], sv[2], 2, [[0.13, 0.83, 0.93], [0.99, 0.88, 0.28]], false);
    }
    var prev = FR[i - 1];
    if (prev && prev.tr !== frame.tr) {
      logEvent('tool', 'Toolhead ' + (frame.tr | 0) + ' engaged at layer ' + (frame.l | 0));
    }
    if (i > 0 && frame.l !== prev.l && (frame.l | 0) % 5 === 0) {
      logEvent('info', 'Layer ' + (frame.l | 0) + ' started at Z' + num(frame.z1, 0).toFixed(2));
    }
    scrub.value = String(i);
    frameLabel.textContent = 'frame ' + i + ' / ' + Math.max(0, N - 1);
  }

  function findNextCrashIndex(fromIdx) {
    for (var i = fromIdx + 1; i < N; i++) {
      if (FR[i].sev === 'FAIL') return i;
    }
    for (var j = 0; j < fromIdx; j++) {
      if (FR[j].sev === 'FAIL') return j;
    }
    for (var k = fromIdx + 1; k < N; k++) {
      if (FR[k].sev === 'WARN') return k;
    }
    for (var m = 0; m < fromIdx; m++) {
      if (FR[m].sev === 'WARN') return m;
    }
    if (FR[fromIdx] && (FR[fromIdx].sev === 'FAIL' || FR[fromIdx].sev === 'WARN')) return fromIdx;
    return -1;
  }

  function jumpToNextCrash() {
    if (!N) return;
    var target = findNextCrashIndex(idx);
    if (target < 0) {
      logEvent('info', 'No crash ahead. Nozzy is bored.');
      return;
    }
    setPlaying(false);
    seek(target, false);
    var now = performance.now();
    if (FR[target].sev === 'WARN') {
      triggerWarn(FR[target], now, true);
    } else {
      triggerFail(FR[target], now, true);
    }
    flyCameraTo(FR[target].x1, FR[target].y1, FR[target].z1);
  }

  function replayCrash() {
    if (!N) return;
    var target = (FR[idx] && (FR[idx].sev === 'FAIL' || FR[idx].sev === 'WARN'))
      ? idx : findNextCrashIndex(Math.max(-1, idx - 1));
    if (target < 0) {
      logEvent('info', 'No crash found to replay.');
      return;
    }
    if (N === 1) {
      setPlaying(false);
      seek(0, false);
      var now = performance.now();
      if (FR[0].sev === 'WARN') triggerWarn(FR[0], now, true);
      else triggerFail(FR[0], now, true);
      flyCameraTo(FR[0].x1, FR[0].y1, FR[0].z1);
      return;
    }
    var leadIn = Math.max(0, target - 25);
    seek(leadIn, false);
    replayTarget = target;
    slowUntil = performance.now() + 9000;
    flyCameraTo(FR[target].x1, FR[target].y1, FR[target].z1);
    setPlaying(true);
    logEvent('info', 'Replaying crash in slow-mo from frame ' + leadIn + '.');
  }

  function seekToFinding(finding) {
    var target = -1;
    for (var i = 0; i < N; i++) {
      if (FR[i].code === finding.code && FR[i].l === finding.layer) { target = i; break; }
    }
    if (target < 0) {
      for (var j = 0; j < N; j++) {
        if (FR[j].code === finding.code) { target = j; break; }
      }
    }
    if (target < 0) {
      for (var k = 0; k < N; k++) {
        if (FR[k].l >= finding.layer) { target = k; break; }
      }
    }
    if (target < 0) target = 0;
    setPlaying(false);
    seek(target, false);
    var now = performance.now();
    if (FR[target] && FR[target].sev === 'FAIL') {
      triggerFail(FR[target], now, true);
    } else if (FR[target] && FR[target].sev === 'WARN') {
      triggerWarn(FR[target], now, true);
    } else {
      markActiveCard(finding.code, finding.layer);
    }
    if (finding.hasCoords) {
      flyCameraTo(finding.x, finding.y, finding.z);
    } else if (FR[target]) {
      flyCameraTo(FR[target].x1, FR[target].y1, FR[target].z1);
    }
    logEvent('info', 'Jumped to ' + (finding.code || 'finding') + ' on layer ' + (finding.layer | 0));
  }

  // -- Sizing (DPR <= 2, dims <= 4096) -----------------------------------
  function fit() {
    var sw = stage.clientWidth || 0;
    var sh = stage.clientHeight || 0;
    if (sw <= 0 || sh <= 0) {
      STAGE_HIDDEN = true;
      return;
    }
    STAGE_HIDDEN = false;
    var dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    W = sw;
    H = sh;
    PX_W = Math.min(4096, Math.max(1, Math.round(W * dpr)));
    PX_H = Math.min(4096, Math.max(1, Math.round(H * dpr)));
    EFF_DPR_X = PX_W / W;
    EFF_DPR_Y = PX_H / H;

    if (glCv.width !== PX_W) glCv.width = PX_W;
    if (glCv.height !== PX_H) glCv.height = PX_H;
    if (bedCv.width !== PX_W) bedCv.width = PX_W;
    if (bedCv.height !== PX_H) bedCv.height = PX_H;

    var tParent = towerCv.parentElement;
    var tw = (tParent && tParent.clientWidth) ? tParent.clientWidth : 0;
    var th = (tParent && tParent.clientHeight) ? tParent.clientHeight : 0;
    if (tw > 0 && th > 0) {
      var tPxW = Math.min(4096, Math.max(1, Math.round(tw * dpr)));
      var tPxH = Math.min(4096, Math.max(1, Math.round(th * dpr)));
      if (towerCv.width !== tPxW) towerCv.width = tPxW;
      if (towerCv.height !== tPxH) towerCv.height = tPxH;
    }
  }

  // -- Main Animation Loop -----------------------------------------------
  function tick(now) {
    var dt = lastTs ? clamp((now - lastTs) / 1000, 0, 0.05) : 0.016;
    lastTs = now;

    if (playing && N > 1) {
      var fps = 10 * mult;
      if (replayTarget >= 0 && idx < replayTarget) {
        fps = 8;
      } else if (now < slowUntil) {
        fps = Math.max(2.5, Math.min(fps * 0.12, 8));
      }
      acc += dt * fps;
      var guard = 0;
      while (acc >= 1 && idx < N - 1 && guard < 4000) {
        acc -= 1;
        idx++;
        guard++;
        onEnter(idx, now);
        if (replayTarget >= 0 && idx >= replayTarget) {
          replayTarget = -1;
          slowUntil = Math.max(slowUntil, now + 2200);
          acc = 0;
          break;
        }
      }
      if (idx >= N - 1) {
        acc = 0;
        replayTarget = -1;
        setPlaying(false);
        maybeVictory(now);
      }
    }

    updateCurPose(dt);
    updateParticles(dt);
    updateCameraMatrices(dt, now);
    updateContinuousSFX();

    if (STAGE_HIDDEN && stage.clientWidth > 0 && stage.clientHeight > 0) {
      fit();
    }
    if (!STAGE_HIDDEN) {
      if (rendererMode === 'webgl') {
        renderWebGL(now);
      }
      drawOverlay(now);
      drawTower();
    }

    if ((now - hudTick) > 85) {
      hudTick = now;
      updateHud(now);
    }

    requestAnimationFrame(tick);
  }

  // -- Camera Mouse / Touch Controls -------------------------------------
  var drag = { active: false, mode: 'orbit', x: 0, y: 0 };

  stage.addEventListener('pointerdown', function (ev) {
    if (ev.target && ev.target.closest && ev.target.closest('.cam-bar')) return;
    ev.preventDefault();
    drag.active = true;
    drag.mode = (ev.button === 2 || ev.shiftKey) ? 'pan' : 'orbit';
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    CAM.goal = null;
    stage.classList.add('dragging');
    if (stage.setPointerCapture) {
      try { stage.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
    }
  });

  stage.addEventListener('pointermove', function (ev) {
    if (!drag.active) return;
    var dx = ev.clientX - drag.x;
    var dy = ev.clientY - drag.y;
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    if (drag.mode === 'orbit') {
      if (CAM.preset === 'top') {
        CAM.preset = 'orbit';
        CAM.fovDeg = 40;
        document.querySelectorAll('#camPills .cam-pill').forEach(function (btn) {
          btn.classList.toggle('active', btn.dataset.cam === 'orbit');
        });
      }
      CAM.yaw -= dx * 0.008;
      CAM.pitch = clamp(CAM.pitch + dy * 0.0075, 0.06, 1.54);
    } else {
      if (CAM.preset === 'follow' || CAM.preset === 'nozzle') {
        CAM.preset = 'orbit';
        document.querySelectorAll('#camPills .cam-pill').forEach(function (btn) {
          btn.classList.toggle('active', btn.dataset.cam === 'orbit');
        });
      }
      var panScale = (BASE_DIST / CAM.zoom) * 0.0014;
      var rx = -Math.sin(CAM.yaw), ry = Math.cos(CAM.yaw);
      var fx = Math.cos(CAM.yaw), fy = Math.sin(CAM.yaw);
      CAM.tx = clamp(CAM.tx - dx * panScale * rx - dy * panScale * fx, -BED.x * 0.5, BED.x * 1.5);
      CAM.ty = clamp(CAM.ty - dx * panScale * ry - dy * panScale * fy, -BED.y * 0.5, BED.y * 1.5);
    }
  });

  function endDrag() {
    drag.active = false;
    stage.classList.remove('dragging');
  }
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', endDrag);
  stage.addEventListener('contextmenu', function (ev) { ev.preventDefault(); });

  stage.addEventListener('wheel', function (ev) {
    ev.preventDefault();
    CAM.goal = null;
    var factor = Math.exp(-ev.deltaY * 0.0012);
    CAM.zoom = clamp(CAM.zoom * factor, 0.25, 8.0);
  }, { passive: false });

  stage.addEventListener('dblclick', function (ev) {
    if (ev.target && ev.target.closest && ev.target.closest('.cam-bar')) return;
    setCamPreset(CAM.preset === 'top' ? 'top' : 'orbit', false);
  });

  // -- WebGL context loss / restore --------------------------------------
  glCv.addEventListener('webglcontextlost', function (ev) {
    ev.preventDefault();
    gl = null;
    GL = null;
    setRendererMode('canvas3d');
    logEvent('warn', 'WebGL context lost; switched cleanly to Canvas3D renderer.');
  });
  glCv.addEventListener('webglcontextrestored', function () {
    initWebGL();
    if (gl && GL) {
      logEvent('info', 'WebGL context restored.');
    }
  });

  // -- UI Wiring ---------------------------------------------------------
  playBtn.addEventListener('click', function () {
    if (!playing && N > 1 && idx >= N - 1) seek(0, false);
    setPlaying(!playing);
  });

  document.querySelectorAll('#pills .pill').forEach(function (pill) {
    pill.addEventListener('click', function () {
      mult = Number(pill.dataset.mult) || 1;
      document.querySelectorAll('#pills .pill').forEach(function (p) { p.classList.remove('active'); });
      pill.classList.add('active');
      var crazy = mult >= 500 && !REDUCED_MOTION;
      stage.classList.toggle('turbo-glow', crazy);
      ctrlBar.classList.toggle('turbo-glow', crazy);
      logEvent('info', 'Playback speed ' + mult + 'x');
    });
  });

  document.querySelectorAll('#camPills .cam-pill').forEach(function (btn) {
    btn.addEventListener('click', function () {
      setCamPreset(btn.dataset.cam || 'orbit', false);
    });
  });

  turntableBtn.addEventListener('click', function () {
    CAM.turntable = !CAM.turntable;
    turntableBtn.classList.toggle('spin-on', CAM.turntable);
  });
  document.getElementById('resetCamBtn').addEventListener('click', function () {
    setCamPreset('orbit', false);
  });

  document.querySelectorAll('#colorPills .pill').forEach(function (btn) {
    btn.addEventListener('click', function () {
      colorMode = Number(btn.dataset.cmode) || 0;
      document.querySelectorAll('#colorPills .pill').forEach(function (p) { p.classList.remove('active'); });
      btn.classList.add('active');
    });
  });

  ghostBtn.addEventListener('click', function () {
    showGhost = !showGhost;
    ghostBtn.classList.toggle('active', showGhost);
  });

  sfxBtn.addEventListener('click', function () {
    sfxEnabled = !sfxEnabled;
    if (sfxEnabled && !ensureAudio()) {
      sfxEnabled = false;
      sfxBtn.textContent = 'SFX: N/A';
      return;
    }
    sfxBtn.classList.toggle('active', sfxEnabled);
    sfxBtn.textContent = sfxEnabled ? 'SFX: On' : 'SFX: Off';
    updateContinuousSFX();
  });

  document.getElementById('jumpBtn').addEventListener('click', jumpToNextCrash);
  document.getElementById('replayBtn').addEventListener('click', replayCrash);
  document.getElementById('travelsTog').addEventListener('change', function (ev) {
    showTravels = ev.target.checked;
  });
  document.getElementById('zonesTog').addEventListener('change', function (ev) {
    showZones = ev.target.checked;
  });
  document.getElementById('autoSlow').addEventListener('change', function (ev) {
    autoslow = ev.target.checked;
  });

  scrub.max = String(Math.max(0, N - 1));
  scrub.addEventListener('input', function () {
    setPlaying(false);
    seek(Number(scrub.value));
  });

  document.querySelectorAll('#sideTabs .side-tab').forEach(function (tabBtn) {
    tabBtn.addEventListener('click', function () {
      var mode = tabBtn.dataset.stab || 'split';
      document.querySelectorAll('#sideTabs .side-tab').forEach(function (b) { b.classList.remove('active'); });
      tabBtn.classList.add('active');
      if (sidePanel) {
        sidePanel.classList.toggle('tab-findings', mode === 'findings');
        sidePanel.classList.toggle('tab-log', mode === 'log');
      }
      fit();
    });
  });

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && AUDIO.ctx && AUDIO.stepGain && AUDIO.noiseGain) {
      var t = AUDIO.ctx.currentTime;
      AUDIO.stepGain.gain.setTargetAtTime(0, t, 0.02);
      AUDIO.noiseGain.gain.setTargetAtTime(0, t, 0.02);
    } else {
      updateContinuousSFX();
    }
  });

  window.addEventListener('keydown', function (ev) {
    var tag = ev.target && ev.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    if (ev.code === 'Space') {
      ev.preventDefault();
      if (!playing && N > 1 && idx >= N - 1) seek(0, false);
      setPlaying(!playing);
    } else if (ev.key === 'n' || ev.key === 'N') {
      ev.preventDefault();
      jumpToNextCrash();
    } else if (ev.key === 'r' || ev.key === 'R') {
      ev.preventDefault();
      setCamPreset('orbit', false);
    }
  });

  window.addEventListener('resize', fit);
  if (window.ResizeObserver) {
    try {
      var ro = new ResizeObserver(fit);
      ro.observe(stage);
      if (towerCv && towerCv.parentElement) ro.observe(towerCv.parentElement);
    } catch (err) { /* ignore */ }
  }

  // -- Boot --------------------------------------------------------------
  buildFindings();
  fit();
  initWebGL();
  setCamPreset(CAM.preset, true);
  updateCurPose(0.016);
  updateHud(performance.now());
  frameLabel.textContent = 'frame 0 / ' + Math.max(0, N - 1);
  setPlaying(N > 1);
  logEvent('info', 'Nozzy 3D Cinema booted (' + rendererMode.toUpperCase() + '). ' + N + ' frames, ' + FIND.length + ' findings.');
  logEvent('info', (META.profile || 'profile') + ' - ' + (META.verdict || 'PASS') + ' - ' + (META.layers | 0) + ' layers');
  if (N > 0) {
    var bootNow = performance.now();
    onEnter(0, bootNow);
    if (N === 1) maybeVictory(bootNow);
    var crashNotes = 0;
    for (var fi = 0; fi < N; fi++) {
      if (FR[fi].sev === 'FAIL') {
        if (crashNotes >= 8) {
          logEvent('fail', 'More crashes ahead - press N or Jump to Next Crash.');
          break;
        }
        crashNotes++;
        logEvent('fail', 'Crash recorded on layer ' + (FR[fi].l | 0) + ': ' + (FR[fi].code || 'FAIL'));
      }
    }
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def render_3d_html_inspector(
    sim: SimulationResult,
    output_path,
    *,
    title: str | None = None,
    source_name: str | None = None,
    mode: str = "3d",
) -> Path:
    """Write a standalone 3D WebGL + Canvas3D Nozzy HTML inspector."""

    payload = build_viewer_payload(
        sim,
        title=title,
        source_name=source_name,
        mode=mode,
    )
    meta = payload["meta"]
    name = meta["source"] or "(unnamed)"
    verdict = meta["verdict"]
    vclass = verdict.lower() if verdict.lower() in ("pass", "warn", "fail") else ""

    summary = "%s - %d layers - %d moves - est %.0fs" % (
        meta["profile"] or "profile",
        meta["layers"],
        meta["moves"],
        meta["estimated"],
    )

    values = {
        "TITLE": _html.escape(meta["title"], quote=True),
        "SOURCE": _html.escape(name, quote=True),
        "META": _html.escape(summary, quote=True),
        "VERDICT": _html.escape(verdict, quote=True),
        "VCLASS": vclass,
        "DATA": _json_for_script(payload),
    }
    page = re.sub(
        r"__PG_(TITLE|SOURCE|META|VERDICT|VCLASS|DATA)__",
        lambda match: values[match.group(1)],
        _PAGE_3D,
    )

    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
