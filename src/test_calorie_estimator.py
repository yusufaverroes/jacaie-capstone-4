"""Unit tests for calorie logic (default + reference mode).

Run from project root:  python -m pytest src/test_calorie_estimator.py -v
Or without pytest:       python -m src.test_calorie_estimator
"""

from __future__ import annotations

from .calorie_estimator import Detection, estimate_default, estimate_reference

# Class ids: 2=Nasi(129/100g), 6=Tahu(80/100g), 9=Telur Rebus(78/butir),
#            10=Tempe(225/100g)


def _box(cid, conf, x1, y1, x2, y2):
    return Detection(cid, conf, x1, y1, x2, y2)


def test_default_per_100g_single():
    res = estimate_default([_box(2, 0.9, 0, 0, 100, 100)])  # Nasi
    assert res.total_calories == 129
    assert res.items[0].grams == 100


def test_default_per_unit_egg():
    res = estimate_default([_box(9, 0.9, 0, 0, 50, 50)])  # Telur Rebus per butir
    assert res.total_calories == 78
    assert res.items[0].grams is None


def test_default_mixed_sum():
    res = estimate_default([
        _box(2, 0.9, 0, 0, 100, 100),   # Nasi 129
        _box(10, 0.9, 0, 0, 100, 100),  # Tempe 225
        _box(9, 0.9, 0, 0, 50, 50),     # Telur Rebus 78
    ])
    assert res.total_calories == 129 + 225 + 78


def test_reference_equal_area_equal_weight():
    # Two identical boxes, same food -> grams scale 1:1 with reference.
    dets = [
        _box(2, 0.9, 0, 0, 100, 100),   # ref Nasi, 200 g
        _box(2, 0.9, 0, 0, 100, 100),   # other Nasi, same area -> 200 g
    ]
    res = estimate_reference(dets, ref_index=0, ref_grams=200)
    assert abs(res.items[0].grams - 200) < 1e-6
    assert abs(res.items[1].grams - 200) < 1e-6
    # 200g Nasi = 2 * 129 each
    assert abs(res.total_calories - 2 * (200 / 100 * 129)) < 1e-6


def test_reference_half_area_same_food():
    # Other box has half the area -> half the grams (same food, weight ratio=1).
    dets = [
        _box(2, 0.9, 0, 0, 100, 100),   # ref, area 10000, 150 g
        _box(2, 0.9, 0, 0, 100, 50),    # area 5000 -> 75 g
    ]
    res = estimate_reference(dets, ref_index=0, ref_grams=150)
    assert abs(res.items[1].grams - 75) < 1e-6


def test_reference_unit_item_not_scaled():
    # Egg (per_unit) keeps per-piece calorie regardless of bbox.
    dets = [
        _box(2, 0.9, 0, 0, 100, 100),   # ref Nasi
        _box(9, 0.9, 0, 0, 200, 200),   # big egg box, still 78 kcal
    ]
    res = estimate_reference(dets, ref_index=0, ref_grams=100)
    egg = next(i for i in res.items if i.name == "Telur Rebus")
    assert egg.calories == 78
    assert egg.grams is None


def test_reference_zero_area_fallback():
    # Degenerate reference bbox -> falls back to default mode.
    dets = [_box(2, 0.9, 50, 50, 50, 50)]  # area 0
    res = estimate_reference(dets, ref_index=0, ref_grams=100)
    assert res.mode == "default"  # fell back


def test_reference_density_correction():
    # Same bbox area, different foods: denser food -> more grams.
    # Tempe weight = 1.0*1.0=1.0 ; Sayur Kangkung = 0.40*0.7=0.28
    dets = [
        _box(10, 0.9, 0, 0, 100, 100),  # ref Tempe, 100 g, weight 1.0
        _box(4, 0.9, 0, 0, 100, 100),   # Kangkung, same area, weight 0.28
    ]
    res = estimate_reference(dets, ref_index=0, ref_grams=100)
    kangkung = res.items[1]
    # grams = 100 * (1.0 area ratio) * (0.28/1.0) = 28 g
    assert abs(kangkung.grams - 28) < 1e-6


def _run_all():
    fns = [v for k, v in globals().items() if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
