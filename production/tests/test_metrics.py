import math

from pearlygates.metrics import (
    jaccard,
    normalized_denoise,
    normalized_denoise_margin,
    normalized_noise,
    normalized_noise_margin,
    nt_nm_sign_conflict,
    robustness_surface_eligible,
)


def test_normalized_denoise_and_noise():
    assert normalized_denoise(7.0, 4.0, 10.0) == 0.5
    assert normalized_noise(7.0, 4.0, 10.0) == 0.5
    assert math.isnan(normalized_denoise(7.0, 10.0, 4.0))
    assert math.isnan(normalized_noise(7.0, 10.0, 4.0))


def test_margin_metrics():
    assert normalized_denoise_margin(2.0, -2.0, 6.0) == 0.5
    assert normalized_noise_margin(2.0, -2.0, 6.0) == 0.5
    assert math.isnan(normalized_denoise_margin(1.0, 5.0, 2.0))


def test_robustness_and_conflict():
    assert robustness_surface_eligible(10.0, 8.0, min_abs_gap=1.5)
    assert not robustness_surface_eligible(10.0, 9.0, min_abs_gap=1.5)
    assert not robustness_surface_eligible(8.0, 10.0, min_abs_gap=1.5)
    assert nt_nm_sign_conflict(0.2, -0.1)
    assert not nt_nm_sign_conflict(float("nan"), -0.1)
    assert jaccard({1, 2}, {2, 3}) == 1 / 3
    assert jaccard(set(), set()) == 1.0
