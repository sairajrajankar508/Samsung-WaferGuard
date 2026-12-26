import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from waferguard.features.polar import angular_bin, extract_features, polar_coords

coord = st.integers(min_value=0, max_value=299)


@given(coord, coord, st.floats(min_value=0, max_value=299, allow_nan=False))
def test_polar_ranges_and_inverse(i: int, j: int, centre: float) -> None:
    r, theta = polar_coords(i, j, centre, centre)
    assert r >= 0 and -np.pi < theta <= np.pi
    assert np.isclose(r * np.cos(theta), j - centre, atol=1e-6)
    assert np.isclose(r * np.sin(theta), centre - i, atol=1e-6)


@given(coord, coord)
def test_radius_is_rotation_invariant(i: int, j: int) -> None:
    c = 149.5  # even width: centre lies between dies
    r, _ = polar_coords(i, j, c, c)
    rotated, _ = polar_coords(j, 2 * c - i, c, c)
    assert np.isclose(r, rotated)


def test_edge_cases() -> None:
    r, theta = polar_coords(5, 5, 5, 5)
    assert r == 0 and theta == 0
    _, west = polar_coords(5, 0, 5, 5)
    assert np.isclose(west, np.pi)
    assert angular_bin(np.pi) == 15
    assert angular_bin(-np.pi + 1e-9) == 0


def _wafer(select) -> np.ndarray:
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.hypot(xx - 31.5, yy - 31.5) / 32
    die = r <= 1
    fail = die & select(r, xx, yy)
    mask = np.where(die, np.clip(np.rint(r * 255), 1, 255), 0)
    return np.stack([die & ~fail, fail, mask]).astype(np.uint8)


def test_radial_profiles_separate_patterns() -> None:
    maps = np.stack(
        [
            _wafer(lambda r, x, y: r < 0.3),
            _wafer(lambda r, x, y: (r > 0.4) & (r < 0.65)),
            _wafer(lambda r, x, y: r > 0.85),
            _wafer(lambda r, x, y: np.abs(y - x) < 1),
            _wafer(lambda r, x, y: r < 0),  # empty wafer
        ]
    )
    out = extract_features(maps)
    profile = out[[f"radial_{k}" for k in range(10)]].to_numpy()
    assert profile[0].argmax() <= 2
    assert 4 <= profile[1].argmax() <= 6
    assert profile[2].argmax() >= 8 and out["edge_ratio"][2] > 0.9
    assert out["lineness"][3] > 0.9 and abs(out["lineness"][0] - 0.5) < 0.05
    assert not np.isnan(out.to_numpy()).any()
    assert out.iloc[4].drop("fail_ratio").abs().sum() == 0
