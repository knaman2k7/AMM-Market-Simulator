"""Checkpoint 07: distribution, path, scenario, paired, Monte Carlo and grid metrics.

Prerequisites: 01–06. Concepts: uncertainty and common random numbers.
Run: python -m pytest -q tests/test_checkpoint_07.py
"""

from dataclasses import replace
import math

import numpy as np
import pytest

from amm_sim.config import ExperimentConfig, ScenarioConfig
from amm_sim.experiments import run_fee_volatility_grid
from amm_sim.models import PathMetrics
from amm_sim.monte_carlo import make_shock_bank, run_monte_carlo
from amm_sim.simulation import simulate_path
from amm_sim.statistics import (
    calculate_fee_policy_flip_rate, compare_paired_scenarios, extract_path_metrics,
    summarize_distribution, summarize_scenario,
)


@pytest.mark.function("summarize_distribution")
def test_distribution() -> None:
    result = summarize_distribution(np.array([1., 2., 3., 4., 5.]))
    assert result.n == 5
    assert (result.mean, result.sample_std, result.median, result.percentile_05,
            result.percentile_95) == pytest.approx((3, math.sqrt(2.5), 3, 1.2, 4.8), rel=1e-12)
    assert (result.ci95_lower, result.ci95_upper) == pytest.approx(
        (3 - 1.96 / math.sqrt(2), 3 + 1.96 / math.sqrt(2)), rel=1e-12,
    )


@pytest.mark.function("summarize_distribution")
@pytest.mark.parametrize("values", [[], [1], [[1, 2]], [1, np.nan], [1, np.inf], ["a", "b"]])
def test_invalid_distribution(values: list[object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        summarize_distribution(np.asarray(values))


@pytest.mark.function("extract_path_metrics")
def test_extract_metrics() -> None:
    config = ScenarioConfig()
    result = simulate_path(np.array([2000., 2500.]), config.initial_pool, 0.003)
    metrics = extract_path_metrics(result)
    expected = PathMetrics(2500, 44728.412360614, 45_000, 0.11821030901535, 0.125,
                           -0.00678969098465, -0.00603528087524, 7.00234772848,
                           271.587639386, 0, 2334.1159094946, 0, 1)
    for name in PathMetrics.__dataclass_fields__:
        assert getattr(metrics, name) == pytest.approx(getattr(expected, name), abs=1e-8), name


@pytest.fixture
def path_data() -> PathMetrics:
    return PathMetrics(2100, 41_400, 41_000, 0.035, 0.025, 0.01,
                       0.00975609756, 20, 30, 200, 1000, 2, 3)


@pytest.mark.function("summarize_scenario")
def test_scenario(path_data: PathMetrics) -> None:
    other = replace(path_data, final_lp_wealth_usdc=41_000, lp_return=0.025,
                    excess_return=0, relative_to_hold=0, nominal_fees_usdc=40,
                    arbitrage_profit_usdc=10, customer_volume_usdc=400,
                    arbitrage_volume_usdc=600, customer_trade_count=4, arbitrage_trade_count=1)
    result = summarize_scenario([path_data, other])
    assert result.probability_lp_outperforms == 0.5
    assert result.lp_returns.mean == pytest.approx(0.03, abs=1e-12)
    assert result.hold_returns.mean == pytest.approx(0.025, abs=1e-12)
    assert result.excess_returns.mean == pytest.approx(0.005, abs=1e-12)
    assert (result.mean_nominal_fees_usdc, result.mean_arbitrage_profit_usdc,
            result.mean_customer_volume_usdc, result.mean_arbitrage_volume_usdc,
            result.mean_customer_trade_count, result.mean_arbitrage_trade_count) == pytest.approx(
        (30, 20, 300, 800, 3, 2), rel=1e-12,
    )


@pytest.mark.function("compare_paired_scenarios")
def test_paired_differences() -> None:
    result = compare_paired_scenarios(np.array([0.03, 0.04, 0.0]), np.array([0.01, 0.01, -0.01]))
    assert result.n == 3
    assert result.mean_difference == pytest.approx(0.02, abs=1e-12)
    assert result.sample_std_difference == pytest.approx(0.01, abs=1e-12)
    assert (result.ci95_lower, result.ci95_upper) == pytest.approx(
        (0.02 - 1.96 * 0.01 / math.sqrt(3), 0.02 + 1.96 * 0.01 / math.sqrt(3)), abs=1e-12,
    )
    with pytest.raises(ValueError):
        compare_paired_scenarios(np.zeros(2), np.zeros(3))


@pytest.mark.function("calculate_fee_policy_flip_rate")
def test_fee_policy_flip(path_data: PathMetrics) -> None:
    baseline = [replace(path_data, excess_return=x) for x in (-0.01, 0, -0.03, -0.02)]
    proposed = [replace(path_data, excess_return=x) for x in (0, 0.01, 0.01, -0.001)]
    assert calculate_fee_policy_flip_rate(baseline, proposed) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.function("make_shock_bank")
def test_shock_bank() -> None:
    shocks = make_shock_bank(12, 4, 3)
    assert shocks.shape == (4, 3) and shocks.dtype == np.float64
    np.testing.assert_array_equal(shocks, np.random.default_rng(12).standard_normal((4, 3)))


@pytest.mark.function("run_monte_carlo")
@pytest.mark.parametrize("shape", [(3,), (3, 1), (2, 2)])
def test_invalid_shock_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        run_monte_carlo(ScenarioConfig(n_paths=3, n_steps=2), np.zeros(shape))


@pytest.mark.function("run_monte_carlo")
def test_monte_carlo_repeatability() -> None:
    config = ScenarioConfig(n_paths=8, n_steps=3)
    shocks = make_shock_bank(42, 8, 3)
    first = run_monte_carlo(config, shocks)
    second = run_monte_carlo(config, shocks)
    assert first.config == config
    assert len(first.path_metrics) == first.summary.excess_returns.n == 8
    assert first.example_path is not None and len(first.example_path.snapshots) == 4
    assert first.path_metrics == second.path_metrics and first.summary == second.summary


@pytest.mark.function("run_fee_volatility_grid")
def test_grid_shape() -> None:
    config = ExperimentConfig(n_paths=4, n_steps=2)
    shock_bank = make_shock_bank(42, 4, 2)
    grid = run_fee_volatility_grid(config, shock_bank)
    assert grid.mode == "ARBITRAGE_ONLY" and len(grid.cells) == 15
    assert {(c.config.sigma, c.config.fee_rate) for c in grid.cells} == {
        (v, f) for v in config.volatility_levels for f in config.fee_levels
    }


@pytest.mark.across_functions
def test_grid_reuses_market_paths() -> None:
    config = ExperimentConfig(n_paths=4, n_steps=2)
    shock_bank = make_shock_bank(42, 4, 2)
    grid = run_fee_volatility_grid(config, shock_bank)
    for sigma in config.volatility_levels:
        expected = run_monte_carlo(ScenarioConfig(sigma=sigma, n_paths=4, n_steps=2), shock_bank)
        for cell in (c for c in grid.cells if c.config.sigma == sigma):
            assert [p.final_external_price for p in cell.path_metrics] == pytest.approx(
                [p.final_external_price for p in expected.path_metrics], rel=1e-12,
            )
            assert len(cell.path_metrics) == config.n_paths


@pytest.mark.across_functions
def test_expected_fee_free_wealth() -> None:
    config = ScenarioConfig(n_steps=4, n_paths=2000, fee_rate=0)
    result = run_monte_carlo(config, make_shock_bank(101, config.n_paths, config.n_steps))
    horizon = config.horizon_days / 365
    expected = 40_000 * math.exp((config.mu / 2 - config.sigma**2 / 8) * horizon)
    variance = expected**2 * math.expm1(config.sigma**2 * horizon / 4)
    observed = np.mean([p.final_lp_wealth_usdc for p in result.path_metrics])
    assert observed == pytest.approx(expected, abs=4 * math.sqrt(variance / config.n_paths))
