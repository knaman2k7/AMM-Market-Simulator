"""Checkpoint 05: exact GBM step and explicit-shock path generation.

Prerequisites: none mathematically, scheduled after 01–04.
Concepts: exponential growth, finite prices and theoretical moments.
Run: python -m pytest -q tests/test_checkpoint_05.py
"""

import math

import numpy as np
import pytest

from amm_sim.prices import calculate_gbm_step, generate_gbm_path


@pytest.mark.function("calculate_gbm_step")
def test_known_step() -> None:
    assert calculate_gbm_step(2000, 0.05, 0.60, 1 / 365, 1) == pytest.approx(2063.072654864, rel=1e-12)


@pytest.mark.function("generate_gbm_path")
@pytest.mark.parametrize("mu,expected", [(0, 2000), (0.05, 2210.341836151295)])
def test_zero_volatility(mu: float, expected: float) -> None:
    path = generate_gbm_path(2000, mu, 0, 1, np.array([1.6, -1.4]))
    assert path.shape == (3,) and path.dtype == np.float64
    assert path[0] == 2000
    assert path[-1] == pytest.approx(expected, rel=1e-12)
    if mu == 0:
        np.testing.assert_array_equal(path, [2000, 2000, 2000])


@pytest.mark.function("generate_gbm_path")
def test_empty_shocks() -> None:
    np.testing.assert_array_equal(generate_gbm_path(2000, 0.05, 0.5, 1 / 365, np.array([])), [2000])


@pytest.mark.function("generate_gbm_path")
def test_repeatability_and_finite_prices() -> None:
    shocks = np.random.default_rng(42).normal(size=120)
    first = generate_gbm_path(2000, 0.05, 0.5, 1 / 365, shocks)
    second = generate_gbm_path(2000, 0.05, 0.5, 1 / 365, shocks)
    assert first.shape == (121,)
    assert np.all(np.isfinite(first) & (first > 0))
    np.testing.assert_array_equal(first, second)


@pytest.mark.function("calculate_gbm_step")
@pytest.mark.parametrize("price", [-1, 0, float("nan"), float("inf")])
def test_invalid_step_price(price: float) -> None:
    with pytest.raises(ValueError):
        calculate_gbm_step(price, 0.05, 0.5, 1 / 365, 0)


@pytest.mark.function("generate_gbm_path")
@pytest.mark.parametrize("price", [-1, 0, float("nan"), float("inf")])
def test_invalid_path_price(price: float) -> None:
    with pytest.raises(ValueError):
        generate_gbm_path(price, 0.05, 0.5, 1 / 365, np.array([]))


@pytest.mark.function("calculate_gbm_step")
@pytest.mark.parametrize("sigma,dt", [(-0.1, 1), (0.5, 0), (0.5, -1), (float("nan"), 1), (0.5, float("inf"))])
def test_invalid_volatility_and_duration(sigma: float, dt: float) -> None:
    with pytest.raises(ValueError):
        calculate_gbm_step(2000, 0.05, sigma, dt, 0)


@pytest.mark.function("generate_gbm_path")
def test_log_return_moments() -> None:
    n, mu, sigma, dt = 6000, 0.05, 0.6, 1 / 365
    shocks = np.random.default_rng(12).normal(size=n)
    path = generate_gbm_path(2000, mu, sigma, dt, shocks)
    returns = np.diff(np.log(path))
    mean = (mu - sigma**2 / 2) * dt
    variance = sigma**2 * dt
    assert np.mean(returns) == pytest.approx(mean, abs=4 * math.sqrt(variance / n))
    assert np.var(returns, ddof=1) == pytest.approx(variance, rel=0.08)


@pytest.mark.function("calculate_gbm_step")
def test_terminal_price_mean() -> None:
    n, p0, mu, sigma, horizon = 5000, 2000, 0.05, 0.5, 30 / 365
    shocks = np.random.default_rng(19).normal(size=n)
    endpoints = [calculate_gbm_step(p0, mu, sigma, horizon, float(z)) for z in shocks]
    mean = p0 * math.exp(mu * horizon)
    var = mean**2 * math.expm1(sigma**2 * horizon)
    assert np.mean(endpoints) == pytest.approx(mean, abs=4 * math.sqrt(var / n))
