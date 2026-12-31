"""Public pytest suite (33 tests) for the 14 Core statistics_core API functions.

Purely self-contained expected values — never imports stdlib `statistics`.
"""

from __future__ import annotations

import math

import pytest


# ------------------------------------------------------------------ mean / fmean
def test_pub_mean_ints(mod):
    res = mod.mean([1, 2, 3, 4, 4])
    assert type(res) is float and res == 2.8


def test_pub_mean_floats(mod):
    res = mod.mean([-1.0, 2.5, 3.25, 5.75])
    assert type(res) is float and res == 2.625


def test_pub_mean_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.mean([])


def test_pub_fmean_basic(mod):
    res = mod.fmean([3.5, 4.0, 5.25])
    assert type(res) is float and res == 4.25


def test_pub_fmean_weighted(mod):
    res = mod.fmean([85, 92, 83, 91], [0.20, 0.20, 0.30, 0.30])
    assert type(res) is float and math.isclose(res, 87.6, rel_tol=1e-12)


def test_pub_fmean_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.fmean([])


# -------------------------------------------------- geometric_mean / harmonic_mean
def test_pub_geometric_mean_basic(mod):
    res = mod.geometric_mean([54, 24, 36])
    assert type(res) is float and math.isclose(res, 36.0, rel_tol=1e-12)


def test_pub_geometric_mean_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.geometric_mean([])


def test_pub_geometric_mean_negative(mod):
    with pytest.raises(mod.StatisticsError):
        mod.geometric_mean([1, -2, 3])


def test_pub_harmonic_mean_basic(mod):
    res = mod.harmonic_mean([40, 60])
    assert type(res) is float and math.isclose(res, 48.0, rel_tol=1e-12)


def test_pub_harmonic_mean_weighted(mod):
    res = mod.harmonic_mean([40, 60], [5, 30])
    assert type(res) is float and math.isclose(res, 56.0, rel_tol=1e-12)


def test_pub_harmonic_mean_zero(mod):
    res = mod.harmonic_mean([0, 40, 60])
    assert type(res) is int and res == 0


def test_pub_harmonic_mean_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.harmonic_mean([])


# ----------------------------------------------------------------------- medians
def test_pub_median_odd(mod):
    res = mod.median([1, 3, 5])
    assert type(res) is int and res == 3


def test_pub_median_even(mod):
    res = mod.median([1, 3, 5, 7])
    assert type(res) is float and res == 4.0


def test_pub_median_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.median([])


def test_pub_median_low_odd(mod):
    res = mod.median_low([1, 3, 5])
    assert type(res) is int and res == 3


def test_pub_median_low_even(mod):
    res = mod.median_low([1, 3, 5, 7])
    assert type(res) is int and res == 3


def test_pub_median_high_odd(mod):
    res = mod.median_high([1, 3, 5])
    assert type(res) is int and res == 3


def test_pub_median_high_even(mod):
    res = mod.median_high([1, 3, 5, 7])
    assert type(res) is int and res == 5


def test_pub_median_grouped_default(mod):
    res = mod.median_grouped([2, 2, 3, 3, 3, 4])
    assert type(res) is float and math.isclose(res, 2.8333333333333335, rel_tol=1e-12)


def test_pub_median_grouped_interval(mod):
    res = mod.median_grouped([1, 2, 2, 3, 4, 4, 4, 4, 4, 5], 2)
    assert type(res) is float and math.isclose(res, 3.4, rel_tol=1e-12)


# --------------------------------------------------------------- mode / multimode
def test_pub_mode_int(mod):
    res = mod.mode([1, 1, 2, 3, 3, 3, 3, 4])
    assert type(res) is int and res == 3


def test_pub_mode_str(mod):
    res = mod.mode(["red", "blue", "blue", "red", "green", "red", "red"])
    assert res == "red"


def test_pub_mode_empty(mod):
    with pytest.raises(mod.StatisticsError):
        mod.mode([])


def test_pub_multimode_basic(mod):
    res = mod.multimode("aabbbbccddddeeffffgg")
    assert res == ["b", "d", "f"]


def test_pub_multimode_empty(mod):
    res = mod.multimode("")
    assert res == []


# --------------------------------------------------------- variance / stdev family
def test_pub_pvariance_basic(mod):
    res = mod.pvariance([0.0, 0.25, 0.25, 1.25, 1.5, 1.75, 2.75, 3.25])
    assert type(res) is float and math.isclose(res, 1.25, rel_tol=1e-12)


def test_pub_pvariance_mu(mod):
    res = mod.pvariance([1, 2, 2, 4, 4, 4, 5, 6], 3.5)
    assert type(res) is float and math.isclose(res, 2.5, rel_tol=1e-12)


def test_pub_variance_basic(mod):
    res = mod.variance([2.75, 1.75, 1.25, 0.25, 0.5, 1.25, 3.5])
    assert type(res) is float and math.isclose(res, 1.3720238095238095, rel_tol=1e-12)


def test_pub_variance_single(mod):
    with pytest.raises(mod.StatisticsError):
        mod.variance([1.0])


def test_pub_pstdev_basic(mod):
    res = mod.pstdev([1.5, 2.5, 2.5, 2.75, 3.25, 4.75])
    assert type(res) is float and math.isclose(res, 0.986893273527251, rel_tol=1e-12)


def test_pub_stdev_basic(mod):
    res = mod.stdev([1.5, 2.5, 2.5, 2.75, 3.25, 4.75])
    assert type(res) is float and math.isclose(res, 1.0810874155219827, rel_tol=1e-12)
