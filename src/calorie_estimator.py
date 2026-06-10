"""Calorie estimation logic: default mode + reference (proportional) mode.

Two modes, both testable in isolation:

* **Default mode**: each detection counts as ONE standard portion.
  ``per_100g`` foods -> their per-100g kcal; ``per_unit`` foods (eggs)
  -> per-piece kcal times the number of detections.

* **Reference mode** (optional extension): the user picks one detected item and
  inputs its real grams. Every other ``per_100g`` item's grams is estimated
  proportionally from the bbox-area ratio, corrected by density*thickness.
  ``per_unit`` items stay unit-counted (their calorie is not gram-based).

Reference-mode formula (per non-reference, per_100g item i vs reference r):

    grams_i  = grams_r * (area_i / area_r) * (w_i / w_r)
    kcal_i   = grams_i / 100 * kcal_per_100g_i

where ``w = density * thickness`` (see density_table.mass_weight). The intuition:
bbox area is a proxy for top-down food area; multiplying by w corrects for foods
that are denser or taller than the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import FOOD_BY_ID, PER_100G, PER_UNIT
from .density_table import mass_weight


@dataclass
class Detection:
    """One detected food item."""

    class_id: int
    confidence: float
    # bbox in pixel coords (x1, y1, x2, y2); origin top-left.
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def name(self) -> str:
        return FOOD_BY_ID[self.class_id].name

    @property
    def basis(self) -> str:
        return FOOD_BY_ID[self.class_id].basis

    @property
    def calorie_per_basis(self) -> float:
        return FOOD_BY_ID[self.class_id].calorie

    @property
    def area(self) -> float:
        """Bbox area in pixels^2 (clamped to >= 0)."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class ItemResult:
    name: str
    basis: str
    count: int            # how many detections folded into this line
    grams: float | None   # estimated grams (None for unit-based items)
    calories: float


@dataclass
class CalorieResult:
    mode: str                       # "default" or "reference"
    items: list[ItemResult] = field(default_factory=list)
    total_calories: float = 0.0
    notes: list[str] = field(default_factory=list)


def estimate_default(detections: list[Detection]) -> CalorieResult:
    """Default mode: 1 detection = 1 standard portion.

    per_100g  -> calorie_per_100g (portion assumed = 100 g)
    per_unit  -> calorie_per_piece (portion assumed = 1 piece)
    """
    result = CalorieResult(mode="default")
    for det in detections:
        food = FOOD_BY_ID[det.class_id]
        grams = 100.0 if food.basis == PER_100G else None
        result.items.append(
            ItemResult(
                name=food.name,
                basis=food.basis,
                count=1,
                grams=grams,
                calories=food.calorie,  # per portion (per 100g OR per piece)
            )
        )
    result.total_calories = sum(i.calories for i in result.items)
    return result


def estimate_reference(
    detections: list[Detection],
    ref_index: int,
    ref_grams: float,
) -> CalorieResult:
    """Reference mode: scale per_100g items proportionally from one known weight.

    Args:
        detections: all detected items.
        ref_index: index into ``detections`` chosen as the reference.
        ref_grams: the user-provided real weight (grams) of the reference item.

    The reference item itself is computed from its given grams. Unit-based items
    (eggs) are never gram-scaled — they stay per-piece. If the reference is a
    unit-based item we still scale others against its bbox, but warn the user.
    """
    result = CalorieResult(mode="reference")

    if not detections:
        result.notes.append("Tidak ada deteksi untuk dihitung.")
        return result
    if not (0 <= ref_index < len(detections)):
        raise IndexError(f"ref_index {ref_index} di luar jangkauan {len(detections)} deteksi")
    if ref_grams <= 0:
        raise ValueError("ref_grams harus > 0")

    ref = detections[ref_index]
    ref_area = ref.area
    ref_weight = mass_weight(ref.name)

    if ref_area <= 0:
        result.notes.append(
            f"Bbox referensi ({ref.name}) punya area 0 — tidak bisa proporsional, "
            "fallback ke default mode."
        )
        return estimate_default(detections)

    if FOOD_BY_ID[ref.class_id].basis == PER_UNIT:
        result.notes.append(
            f"Item referensi ({ref.name}) berbasis per-butir; estimasi gramasi "
            "item lain tetap dihitung tapi konversinya lebih kasar."
        )

    for i, det in enumerate(detections):
        food = FOOD_BY_ID[det.class_id]

        if food.basis == PER_UNIT:
            # Unit-based: not gram-scaled, just per-piece calorie.
            result.items.append(
                ItemResult(
                    name=food.name, basis=PER_UNIT, count=1,
                    grams=None, calories=food.calorie,
                )
            )
            continue

        if i == ref_index:
            grams = ref_grams
        else:
            area_ratio = det.area / ref_area
            weight_ratio = mass_weight(food.name) / ref_weight if ref_weight else 1.0
            grams = ref_grams * area_ratio * weight_ratio

        calories = grams / 100.0 * food.calorie
        result.items.append(
            ItemResult(
                name=food.name, basis=PER_100G, count=1,
                grams=grams, calories=calories,
            )
        )

    result.total_calories = sum(i.calories for i in result.items)
    return result
