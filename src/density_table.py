"""Density + thickness factors for the reference (proportional) calorie mode.

These are loaded as a data structure (not hardcoded inside the estimator) so the
table stays inspectable and tunable. Values are approximate, sourced from
USDA FoodData Central + Tabel Komposisi Pangan Indonesia (TKPI), as a starting
point. They are effective constants for a top-down bbox-area heuristic, not
physical ground truth (an approximation; see the calorie-logic notebook).

``density``    : g/cm^3, packing density of the cooked food.
``thickness``  : unitless factor approximating relative food height in a
                 top-down photo (a rice pyramid is "taller" than a flat omelette).

Together ``density * thickness`` is the per-area mass weight used to convert a
bbox-area ratio into a relative mass ratio in reference mode.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DensityEntry:
    density: float    # g/cm^3
    thickness: float  # relative top-down height factor


# Keyed by clean display name (see config.FOOD_CLASSES). Classes with no data
# (Sayur Bayam, Sayur Sop, Tumis Buncis, Capcay, food-z7P4) are still listed for
# completeness but will not appear in detections.
DENSITY_TABLE: dict[str, DensityEntry] = {
    "Ayam Goreng": DensityEntry(0.65, 1.0),
    "Capcay": DensityEntry(0.55, 0.7),
    "Nasi": DensityEntry(0.75, 1.3),
    "Sayur Bayam": DensityEntry(0.40, 0.7),
    "Sayur Kangkung": DensityEntry(0.40, 0.7),
    "Sayur Sop": DensityEntry(0.50, 0.5),
    "Tahu": DensityEntry(1.05, 1.0),
    "Telur Dadar": DensityEntry(0.90, 0.8),
    "Telur Mata Sapi": DensityEntry(1.00, 0.7),
    "Telur Rebus": DensityEntry(1.00, 1.0),
    "Tempe": DensityEntry(1.00, 1.0),
    "Tumis Buncis": DensityEntry(0.55, 0.9),
}

# Fallback for any food missing from the table (neutral weight).
DEFAULT_DENSITY = DensityEntry(0.70, 1.0)


def mass_weight(food_name: str) -> float:
    """Return density * thickness for a food, with a neutral fallback.

    This is the per-area mass weight used in reference-mode proportional scaling.
    """
    entry = DENSITY_TABLE.get(food_name, DEFAULT_DENSITY)
    return entry.density * entry.thickness
