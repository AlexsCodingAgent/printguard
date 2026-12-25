"""Printer profiles and four-zone toolhead clearance geometry.

The toolhead is modelled as a stack of axis-aligned boxes measured upward from
the nozzle tip.  For an obstacle whose top sits at ``obstacle_top_z`` and a
nozzle tip at ``nozzle_z``::

    dz = obstacle_top_z - nozzle_z

``dz < 0`` means the obstacle is below the tip, so the toolhead cannot touch
it.  Each :class:`ToolheadZone` covers ``[z_min_mm, z_max_mm)`` above the tip
and reaches a fixed distance in ``-X``, ``+X``, ``-Y`` and ``+Y``.

All geometry is millimetres.  Pure standard library, no external
dependencies, no user-specific paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "INF",
    "ToolheadZone",
    "PrinterProfile",
    "PROFILE_IDS",
    "PROFILES",
    "get_profile",
    "list_profiles",
]

INF = float("inf")


@dataclass(frozen=True)
class ToolheadZone:
    """One horizontal slab of the toolhead, measured from the nozzle tip.

    ``dx_neg_mm`` / ``dx_pos_mm`` are how far the slab reaches toward ``-X``
    and ``+X``.  ``dy_neg_mm`` / ``dy_pos_mm`` do the same for ``-Y`` / ``+Y``.
    A printed bed-slinger or CoreXY toolhead is symmetric in X and asymmetric
    in Y (the duct and fan sit behind or in front of the nozzle).
    """

    name: str
    z_min_mm: float
    z_max_mm: float
    dx_neg_mm: float
    dx_pos_mm: float
    dy_neg_mm: float
    dy_pos_mm: float

    def contains_dz(self, dz_mm: float) -> bool:
        """True when ``dz_mm`` falls inside this zone's vertical band."""

        return self.z_min_mm <= dz_mm < self.z_max_mm

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "z_min_mm": self.z_min_mm,
            "z_max_mm": self.z_max_mm,
            "dx_neg_mm": self.dx_neg_mm,
            "dx_pos_mm": self.dx_pos_mm,
            "dy_neg_mm": self.dy_neg_mm,
            "dy_pos_mm": self.dy_pos_mm,
        }


@dataclass(frozen=True)
class PrinterProfile:
    """Static machine limits plus the four-zone toolhead envelope."""

    id: str
    name: str
    bed_x_mm: float
    bed_y_mm: float
    bed_z_mm: float
    usable_x_mm: float
    usable_y_mm: float
    usable_z_mm: float
    safety_margin_mm: float
    max_flow_pla_mm3_s: float
    max_flow_petg_mm3_s: float
    max_accel_mm_s2: float
    max_jerk_mm_s: float
    vfa_band_hz: tuple[float, float]
    zones: tuple[ToolheadZone, ...]
    #: True for machines with a nozzle per tool (FlashForge Creator 5 Pro,
    #: toolchanger / IDEX class): a colour swap does not need a purge volume
    #: because the new filament never enters the old nozzle.
    independent_toolheads: bool = False
    #: False when a multi-colour job may legitimately run without a prime
    #: tower (independent toolheads, or a by-object plate).
    requires_prime_tower: bool = True

    # -- bed geometry -----------------------------------------------------

    def usable_bounds_xy(self) -> tuple[float, float, float, float]:
        """Return ``(x_min, y_min, x_max, y_max)`` of the usable bed area.

        The usable area is centred on the physical bed, so the unusable strip
        is split evenly between the two sides of each axis.
        """

        x_min = (self.bed_x_mm - self.usable_x_mm) / 2.0
        y_min = (self.bed_y_mm - self.usable_y_mm) / 2.0
        return (x_min, y_min, x_min + self.usable_x_mm, y_min + self.usable_y_mm)

    # -- toolhead envelope ------------------------------------------------

    def zone_for_dz(self, dz_mm: float) -> ToolheadZone | None:
        """Return the zone covering ``dz_mm`` above the nozzle tip, if any."""

        for zone in self.zones:
            if zone.z_min_mm <= dz_mm < zone.z_max_mm:
                return zone
        return None

    def directional_clearance_mm(
        self, dz_mm: float
    ) -> tuple[float, float, float, float]:
        """Required ``(dx_neg, dx_pos, dy_neg, dy_pos)`` clearance at ``dz_mm``.

        ``dz_mm`` is the obstacle height above the nozzle tip.  Obstacles below
        the tip return ``(inf, inf, inf, inf)`` because nothing can touch.
        Heights above every zone fall back to the widest zone in the profile.
        """

        if dz_mm < 0.0 or not self.zones:
            return (INF, INF, INF, INF)

        for zone in self.zones:
            if zone.z_min_mm <= dz_mm < zone.z_max_mm:
                return (
                    zone.dx_neg_mm,
                    zone.dx_pos_mm,
                    zone.dy_neg_mm,
                    zone.dy_pos_mm,
                )

        widest = max(
            self.zones,
            key=lambda z: (
                z.dx_neg_mm + z.dx_pos_mm + z.dy_neg_mm + z.dy_pos_mm
            ),
        )
        return (
            widest.dx_neg_mm,
            widest.dx_pos_mm,
            widest.dy_neg_mm,
            widest.dy_pos_mm,
        )

    def collides_directional(
        self,
        dx_obs_mm: float,
        dy_obs_mm: float,
        dz_mm: float,
        pad_mm: float = 0.5,
    ) -> tuple[bool, float]:
        """Test one obstacle against the toolhead at ``dz_mm`` above the tip.

        ``dx_obs_mm`` / ``dy_obs_mm`` are the signed offsets of the obstacle
        from the nozzle.  Returns ``(collides, clearance_mm)``.

        ``clearance_mm`` is positive when the obstacle is outside the
        footprint (true distance to the box edge) and is the smallest
        remaining margin when the obstacle is inside the footprint.  Any
        obstacle inside the footprint collides; ``pad_mm`` widens the test so
        an obstacle just outside the box is flagged before it touches.
        """

        xn, xp, yn, yp = self.directional_clearance_mm(dz_mm)
        if not math.isfinite(xn):
            return (False, INF)

        # Signed distance to each pair of faces.  Negative means outside.
        x_margin = min(dx_obs_mm + xn, xp - dx_obs_mm)
        y_margin = min(dy_obs_mm + yn, yp - dy_obs_mm)

        if x_margin >= 0.0 and y_margin >= 0.0:
            # Inside the toolhead envelope: a collision by definition.
            return (True, min(x_margin, y_margin))

        outside = math.hypot(max(0.0, -x_margin), max(0.0, -y_margin))
        return (outside < pad_mm, outside)

    # -- serialisation ----------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "bed_x_mm": self.bed_x_mm,
            "bed_y_mm": self.bed_y_mm,
            "bed_z_mm": self.bed_z_mm,
            "usable_x_mm": self.usable_x_mm,
            "usable_y_mm": self.usable_y_mm,
            "usable_z_mm": self.usable_z_mm,
            "safety_margin_mm": self.safety_margin_mm,
            "max_flow_pla_mm3_s": self.max_flow_pla_mm3_s,
            "max_flow_petg_mm3_s": self.max_flow_petg_mm3_s,
            "max_accel_mm_s2": self.max_accel_mm_s2,
            "max_jerk_mm_s": self.max_jerk_mm_s,
            "vfa_band_hz": list(self.vfa_band_hz),
            "usable_bounds_xy": list(self.usable_bounds_xy()),
            "zones": [zone.to_dict() for zone in self.zones],
            "independent_toolheads": self.independent_toolheads,
            "requires_prime_tower": self.requires_prime_tower,
        }


# ---------------------------------------------------------------------------
# Zone helpers
# ---------------------------------------------------------------------------


def _zone(
    name: str,
    z_min: float,
    z_max: float,
    dx_neg: float,
    dx_pos: float,
    dy_neg: float,
    dy_pos: float,
) -> ToolheadZone:
    return ToolheadZone(name, z_min, z_max, dx_neg, dx_pos, dy_neg, dy_pos)


def _gantry(z_min: float, z_max: float, reach: float = 256.0) -> ToolheadZone:
    return ToolheadZone("x_gantry", z_min, z_max, reach, reach, reach, reach)


# --- Bambu Lab P2S (reference geometry, given in the product spec) ---------

_P2S_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.4, 3.0, 3.0, 3.0, 3.0),
    _zone("silicone_sock", 2.4, 4.5, 8.5, 8.5, 11.5, 10.5),
    _zone("duct_shroud", 4.5, 25.0, 24.0, 24.0, 34.0, 43.0),
    _gantry(25.0, 256.0, 256.0),
)

# --- Bambu Lab P1S ---------------------------------------------------------

_P1S_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.4, 3.0, 3.0, 3.0, 3.0),
    _zone("silicone_sock", 2.4, 4.5, 8.5, 8.5, 11.5, 10.5),
    _zone("duct_shroud", 4.5, 26.0, 24.0, 24.0, 33.0, 41.0),
    _gantry(26.0, 256.0, 256.0),
)

# --- Bambu Lab X1 Carbon (lidar window adds ~1 mm to the front duct) ------

_X1C_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.4, 3.0, 3.0, 3.0, 3.0),
    _zone("silicone_sock", 2.4, 4.5, 8.5, 8.5, 11.5, 10.5),
    _zone("duct_shroud", 4.5, 26.0, 24.0, 24.0, 34.0, 44.0),
    _gantry(26.0, 256.0, 256.0),
)

# --- Bambu Lab A1 (bed slinger, compact toolhead) -------------------------

_A1_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.2, 2.5, 2.5, 2.5, 2.5),
    _zone("silicone_sock", 2.2, 4.5, 7.5, 7.5, 10.0, 9.5),
    _zone("duct_shroud", 4.5, 20.0, 20.0, 20.0, 28.0, 36.0),
    _gantry(20.0, 256.0, 256.0),
)

# --- Bambu Lab A1 mini ----------------------------------------------------

_A1_MINI_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.2, 2.2, 2.2, 2.2, 2.2),
    _zone("silicone_sock", 2.2, 4.5, 6.5, 6.5, 8.5, 8.0),
    _zone("duct_shroud", 4.5, 18.0, 17.0, 17.0, 24.0, 31.0),
    _gantry(18.0, 180.0, 180.0),
)

# --- Prusa MK4S (Nextruder, compact shroud) ------------------------------

_MK4S_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.0, 2.0, 2.0, 2.0, 2.0),
    _zone("silicone_sock", 2.0, 4.0, 7.0, 7.0, 9.0, 8.0),
    _zone("duct_shroud", 4.0, 22.0, 21.0, 21.0, 29.0, 34.0),
    _gantry(22.0, 220.0, 250.0),
)

# --- Voron 2.4 350 (CoreXY, afterburner / stealthburner duct) ------------

_VORON_350_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.5, 2.5, 2.5, 2.5, 2.5),
    _zone("silicone_sock", 2.5, 4.5, 8.0, 8.0, 10.0, 9.5),
    _zone("duct_shroud", 4.5, 24.0, 23.0, 23.0, 32.0, 40.0),
    _gantry(24.0, 330.0, 350.0),
)

# --- Generic CoreXY 256 --------------------------------------------------

_GENERIC_COREXY_ZONES = (
    _zone("nozzle_tip_cone", 0.0, 2.4, 3.0, 3.0, 3.0, 3.0),
    _zone("silicone_sock", 2.4, 4.5, 8.0, 8.0, 11.0, 10.0),
    _zone("duct_shroud", 4.5, 26.0, 23.0, 23.0, 32.0, 40.0),
    _gantry(26.0, 256.0, 256.0),
)

# --- FlashForge Creator 5 Pro (4 independent toolheads) -------------------
# Bed / usable volume / flow limits read from the machine's own Orca presets
# (print-designs/benchy-dualprint/slicer/machine_c5_safe.json + fil_c5_slot*.json:
# 256^3, printable_area 0..256, PLA 12 mm3/s, PETG 18 mm3/s).
# The shroud zones are the generic CoreXY widths as a deliberately wide
# placeholder: the C5P toolhead has not been calipered, and an over-wide
# envelope errs toward flagging rather than missing a crash.  Replace them
# with measured values when available.
_C5P_ZONES = _GENERIC_COREXY_ZONES


_PROFILE_LIST = (
    PrinterProfile(
        id="bambu_p2s",
        name="Bambu Lab P2S",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=248.0,
        usable_y_mm=248.0,
        usable_z_mm=250.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=21.0,
        max_flow_petg_mm3_s=12.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=9.0,
        vfa_band_hz=(45.0, 60.0),
        zones=_P2S_ZONES,
    ),
    PrinterProfile(
        id="bambu_p1s",
        name="Bambu Lab P1S",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=248.0,
        usable_y_mm=248.0,
        usable_z_mm=250.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=21.0,
        max_flow_petg_mm3_s=12.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=9.0,
        vfa_band_hz=(45.0, 60.0),
        zones=_P1S_ZONES,
    ),
    PrinterProfile(
        id="bambu_x1c",
        name="Bambu Lab X1 Carbon",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=248.0,
        usable_y_mm=248.0,
        usable_z_mm=250.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=21.0,
        max_flow_petg_mm3_s=12.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=9.0,
        vfa_band_hz=(45.0, 60.0),
        zones=_X1C_ZONES,
    ),
    PrinterProfile(
        id="bambu_a1",
        name="Bambu Lab A1",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=248.0,
        usable_y_mm=248.0,
        usable_z_mm=250.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=18.0,
        max_flow_petg_mm3_s=10.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=8.0,
        vfa_band_hz=(40.0, 55.0),
        zones=_A1_ZONES,
    ),
    PrinterProfile(
        id="bambu_a1_mini",
        name="Bambu Lab A1 mini",
        bed_x_mm=180.0,
        bed_y_mm=180.0,
        bed_z_mm=180.0,
        usable_x_mm=172.0,
        usable_y_mm=172.0,
        usable_z_mm=175.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=16.0,
        max_flow_petg_mm3_s=9.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=8.0,
        vfa_band_hz=(45.0, 60.0),
        zones=_A1_MINI_ZONES,
    ),
    PrinterProfile(
        id="prusa_mk4s",
        name="Prusa MK4S",
        bed_x_mm=250.0,
        bed_y_mm=210.0,
        bed_z_mm=220.0,
        usable_x_mm=240.0,
        usable_y_mm=200.0,
        usable_z_mm=215.0,
        safety_margin_mm=2.0,
        max_flow_pla_mm3_s=22.0,
        max_flow_petg_mm3_s=13.0,
        max_accel_mm_s2=8000.0,
        max_jerk_mm_s=8.0,
        vfa_band_hz=(40.0, 55.0),
        zones=_MK4S_ZONES,
    ),
    PrinterProfile(
        id="voron_24_350",
        name="Voron 2.4 350",
        bed_x_mm=350.0,
        bed_y_mm=350.0,
        bed_z_mm=330.0,
        usable_x_mm=340.0,
        usable_y_mm=340.0,
        usable_z_mm=325.0,
        safety_margin_mm=2.0,
        max_flow_pla_mm3_s=25.0,
        max_flow_petg_mm3_s=14.0,
        max_accel_mm_s2=10000.0,
        max_jerk_mm_s=10.0,
        vfa_band_hz=(35.0, 50.0),
        zones=_VORON_350_ZONES,
    ),
    PrinterProfile(
        id="generic_corexy_256",
        name="Generic CoreXY 256",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=248.0,
        usable_y_mm=248.0,
        usable_z_mm=248.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=18.0,
        max_flow_petg_mm3_s=10.0,
        max_accel_mm_s2=5000.0,
        max_jerk_mm_s=8.0,
        vfa_band_hz=(40.0, 60.0),
        zones=_GENERIC_COREXY_ZONES,
    ),
    PrinterProfile(
        id="flashforge_c5p",
        name="FlashForge Creator 5 Pro",
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        usable_x_mm=256.0,
        usable_y_mm=256.0,
        usable_z_mm=256.0,
        safety_margin_mm=1.5,
        max_flow_pla_mm3_s=12.0,
        max_flow_petg_mm3_s=18.0,
        max_accel_mm_s2=3000.0,
        max_jerk_mm_s=9.0,          # machine_c5_safe.json machine_max_jerk_x/y
        vfa_band_hz=(40.0, 60.0),
        zones=_C5P_ZONES,
        independent_toolheads=True,
        requires_prime_tower=False,
    ),
)


PROFILES: dict[str, PrinterProfile] = {p.id: p for p in _PROFILE_LIST}
PROFILE_IDS: tuple[str, ...] = tuple(p.id for p in _PROFILE_LIST)


def _norm(name: str) -> str:
    """Normalise a profile name for lookup."""

    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )


_ALIASES: dict[str, str] = {
    # Bambu family
    "p2s": "bambu_p2s",
    "bambu_p2s": "bambu_p2s",
    "bambu": "bambu_p2s",
    "p1s": "bambu_p1s",
    "bambu_p1s": "bambu_p1s",
    "x1c": "bambu_x1c",
    "x1": "bambu_x1c",
    "bambu_x1c": "bambu_x1c",
    "bambu_x1_carbon": "bambu_x1c",
    "a1": "bambu_a1",
    "bambu_a1": "bambu_a1",
    "a1mini": "bambu_a1_mini",
    "a1_mini": "bambu_a1_mini",
    "bambu_a1_mini": "bambu_a1_mini",
    # Prusa
    "mk4s": "prusa_mk4s",
    "mk4": "prusa_mk4s",
    "prusa_mk4s": "prusa_mk4s",
    "prusa": "prusa_mk4s",
    # Voron
    "voron": "voron_24_350",
    "voron_2_4_350": "voron_24_350",
    "voron_24": "voron_24_350",
    "voron_24_350": "voron_24_350",
    "voron_2_4": "voron_24_350",
    # FlashForge Creator 5 Pro
    "c5p": "flashforge_c5p",
    "c5pro": "flashforge_c5p",
    "c5_pro": "flashforge_c5p",
    "flashforge": "flashforge_c5p",
    "flashforge_c5p": "flashforge_c5p",
    "creator5": "flashforge_c5p",
    "creator_5_pro": "flashforge_c5p",
    # Generic
    "generic": "generic_corexy_256",
    "corexy": "generic_corexy_256",
    "generic_corexy": "generic_corexy_256",
    "generic_corexy_256": "generic_corexy_256",
}


def list_profiles() -> list[str]:
    """Return every built-in profile id, sorted alphabetically."""

    return sorted(PROFILES)


def get_profile(name: str) -> PrinterProfile:
    """Resolve a profile id or alias to a :class:`PrinterProfile`.

    Raises ``KeyError`` with the available ids when the name is unknown.
    """

    key = _norm(name)
    direct = PROFILES.get(key)
    if direct is not None:
        return direct
    alias = _ALIASES.get(key)
    if alias is not None:
        return PROFILES[alias]
    raise KeyError(
        f"unknown printer profile {name!r}; available: {', '.join(list_profiles())}"
    )
