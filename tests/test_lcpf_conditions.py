import numpy as np
import pytest

from src.lcpf.conditions import Condition, FisheyeSetup, condition_hooks, condition_image, parse_conditions
from src.lcpf.lens import EquidistantFisheye, default_rectified_view, rectify, warp_to_fisheye

SETUP = FisheyeSetup(80.0, "contain", 60.0)


def test_parse_conditions_validates():
    conds = parse_conditions({"A": {"pixels": "clean"}, "C": {"pixels": "fisheye", "k": 1.1}, "E": {"pixels": "fisheye", "k": 2, "target": "vit"}})
    assert [c.name for c in conds] == ["A", "C", "E"]
    assert not conds[0].is_lcpf and conds[1].is_lcpf and conds[1].target == "both" and conds[2].target == "vit"
    for bad in ({"pixels": "rectified", "k": 2}, {"pixels": "fisheye", "k": 0.5}, {"pixels": "clean", "target": "vit"},
                {"pixels": "fisheye", "k": 2, "target": "all"}, {"pixels": "warped"}, {"pixels": "clean", "extra": 1}):
        with pytest.raises(ValueError):
            Condition.from_config("x", bad)


def test_condition_image_matches_lens_functions():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (60, 90, 3), dtype=np.uint8)
    lens = EquidistantFisheye.from_size(90, 60, 80.0, "contain")
    assert condition_image(img, Condition("A", "clean"), SETUP) is img
    fish = condition_image(img, Condition("B", "fisheye"), SETUP)
    np.testing.assert_array_equal(fish, warp_to_fisheye(img, lens))
    np.testing.assert_array_equal(condition_image(img, Condition("C", "fisheye", 1.1), SETUP), fish)
    rect = condition_image(img, Condition("F", "rectified"), SETUP)
    np.testing.assert_array_equal(rect, rectify(fish, lens, default_rectified_view(lens, 60.0)))
    assert fish.shape == rect.shape == img.shape and fish[0, 0].sum() == 0  # contain: black corner
    wide = condition_image(img, Condition.from_config("F75", {"pixels": "rectified", "theta_limit_deg": 75}), SETUP)
    np.testing.assert_array_equal(wide, rectify(fish, lens, default_rectified_view(lens, 75.0)))
    assert not np.array_equal(wide, rect)
    for bad in ({"pixels": "fisheye", "theta_limit_deg": 70}, {"pixels": "rectified", "theta_limit_deg": 95}):
        with pytest.raises(ValueError):
            Condition.from_config("x", bad)


def test_condition_hooks():
    assert condition_hooks(Condition("B", "fisheye"), (90, 60), SETUP) == {"vit": None, "llm": None}
    both = condition_hooks(Condition("C", "fisheye", 1.1), (90, 60), SETUP)
    vit_only = condition_hooks(Condition("E", "fisheye", 2.0, "vit"), (90, 60), SETUP)
    assert both["vit"] is both["llm"] and vit_only["llm"] is None
    f11, f2 = both["vit"](4, 6), vit_only["vit"](4, 6)
    assert f11.vit.shape == (4, 6, 2) and np.all(np.isfinite(f11.vit)) and np.isfinite(f11.scale)
    # k = 1.1 (near pinhole) spreads the periphery more than k = 2, relative to an inner patch
    c = np.array([1.5, 2.5])

    def spread(f) -> float:
        return float(np.abs(f.vit[0, 0] - c).sum() / np.abs(f.vit[1, 2] - c).sum())

    assert spread(f11) > spread(f2)


def test_fishrope_condition():
    c = Condition.from_config("fr", {"pixels": "fisheye", "positions": "fishrope"})
    assert c.fishrope and not c.is_lcpf
    hooks = condition_hooks(c, (90, 60), SETUP)
    assert hooks["llm"] is None and hooks["vit"](4, 6).vit.shape == (4, 6, 2)
    for bad in ({"pixels": "clean", "positions": "fishrope"}, {"pixels": "fisheye", "positions": "fishrope", "k": 2},
                {"pixels": "fisheye", "positions": "fishrope", "target": "vit"}, {"pixels": "fisheye", "positions": "polar"}):
        with pytest.raises(ValueError):
            Condition.from_config("x", bad)
