"""Checkpoint 09: shock aggregation, sample convergence and time-step studies.

Prerequisites: 01–07. Concepts: Brownian alignment, sample prefixes and output integrity.
Run: python -m pytest -q tests/test_checkpoint_09.py
"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from amm_sim.cli import main
from amm_sim.config import ScenarioConfig
from amm_sim.experiments import (
    aggregate_normal_shocks, run_convergence_study, run_timestep_sensitivity,
)
from amm_sim.monte_carlo import make_shock_bank, run_monte_carlo
from amm_sim.prices import generate_gbm_path


@pytest.mark.function("aggregate_normal_shocks")
def test_shock_aggregation() -> None:
    fine = np.array([[1., 1., 1., 1., 0., 2., 0., 2.], [2., -2., 6., 2., -1., 0., -3., 0.]])
    coarse = aggregate_normal_shocks(fine, 4)
    assert coarse.shape == (2, 2) and coarse.dtype == np.float64
    np.testing.assert_allclose(coarse, [[2, 2], [4, -2]], atol=1e-12, rtol=0)


@pytest.mark.function("aggregate_normal_shocks")
@pytest.mark.parametrize("shape,factor", [((4,), 2), ((2, 5), 2), ((2, 4), 0), ((2, 4), -1)])
def test_invalid_aggregation(shape: tuple[int, ...], factor: int) -> None:
    with pytest.raises(ValueError):
        aggregate_normal_shocks(np.zeros(shape), factor)


@pytest.mark.across_functions
def test_aligned_external_path() -> None:
    fine = make_shock_bank(13, 3, 24)
    coarse = aggregate_normal_shocks(fine, 4)
    for fine_path, coarse_path in zip(fine, coarse, strict=True):
        fine_prices = generate_gbm_path(2000, 0.05, 0.8, 30 / (365 * 24), fine_path)
        coarse_prices = generate_gbm_path(2000, 0.05, 0.8, 30 / (365 * 6), coarse_path)
        np.testing.assert_allclose(fine_prices[::4], coarse_prices, rtol=1e-12, atol=1e-10)


@pytest.mark.function("run_convergence_study")
def test_convergence_counts() -> None:
    config = ScenarioConfig(n_paths=6, n_steps=2)
    shocks = np.array([[0, 0], [1, 0], [-1, 0], [1, 1], [5, -2], [2, 2]], dtype=np.float64)
    counts = [2, 4, 6]
    rows = run_convergence_study(config, shocks, counts)
    assert [row.n_paths for row in rows] == counts


@pytest.mark.across_functions
def test_convergence_uses_requested_prefixes() -> None:
    config = ScenarioConfig(n_paths=6, n_steps=2)
    shocks = np.array([[0, 0], [1, 0], [-1, 0], [1, 1], [5, -2], [2, 2]], dtype=np.float64)
    rows = run_convergence_study(config, shocks, [2, 4, 6])
    for row in rows:
        direct = run_monte_carlo(replace(config, n_paths=row.n_paths), shocks[:row.n_paths])
        summary = direct.summary.excess_returns
        assert (row.mean_excess_return, row.ci95_lower, row.ci95_upper) == pytest.approx(
            (summary.mean, summary.ci95_lower, summary.ci95_upper), abs=1e-12,
        )


@pytest.mark.function("run_convergence_study")
def test_invalid_convergence_count() -> None:
    config = ScenarioConfig(n_paths=6, n_steps=2)
    shocks = np.zeros((6, 2))
    with pytest.raises(ValueError):
        run_convergence_study(config, shocks, [7])


@pytest.mark.function("run_timestep_sensitivity")
def test_timestep_counts() -> None:
    config = ScenarioConfig(horizon_days=17, n_paths=4, n_steps=12, fee_rate=0.01)
    fine = make_shock_bank(22, 4, 12)
    counts = [2, 4, 12]
    rows = run_timestep_sensitivity(config, fine, counts)
    assert [row.n_steps for row in rows] == counts


@pytest.mark.across_functions
def test_timestep_uses_aligned_increments_and_same_horizon() -> None:
    config = ScenarioConfig(horizon_days=17, n_paths=4, n_steps=12, fee_rate=0.01)
    fine = make_shock_bank(22, 4, 12)
    rows = run_timestep_sensitivity(config, fine, [2, 4, 12])
    for row in rows:
        direct_config = replace(config, n_steps=row.n_steps)
        shocks = aggregate_normal_shocks(fine, 12 // row.n_steps)
        direct = run_monte_carlo(direct_config, shocks)
        assert direct.config.horizon_days == 17
        assert direct.config.dt_years == pytest.approx(17 / (365 * row.n_steps), rel=1e-12)
        assert direct.config.customer_flow_enabled is False
        summary = direct.summary.excess_returns
        assert (row.mean_excess_return, row.ci95_lower, row.ci95_upper) == pytest.approx(
            (summary.mean, summary.ci95_lower, summary.ci95_upper), abs=1e-12,
        )


@pytest.mark.across_functions
def test_cli_serializes_actual_study(tmp_path: Path) -> None:
    main(["experiment", "convergence", "--n-paths", "4", "--n-steps", "2",
          "--path-counts", "2", "4", "--output-dir", str(tmp_path)])
    config = ScenarioConfig(n_paths=4, n_steps=2)
    rows = run_convergence_study(config, make_shock_bank(config.seed, 4, 2), [2, 4])
    with (tmp_path / "tables/convergence.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(rows) == 2
    for actual, expected in zip(table, rows, strict=True):
        assert int(actual["n_paths"]) == expected.n_paths
        assert float(actual["mean_excess_return"]) == pytest.approx(expected.mean_excess_return, abs=1e-12)
        assert float(actual["ci95_lower"]) == pytest.approx(expected.ci95_lower, abs=1e-12)
        assert float(actual["ci95_upper"]) == pytest.approx(expected.ci95_upper, abs=1e-12)
    manifest = json.loads((tmp_path / "manifests/convergence.json").read_text())
    assert manifest["seed"] == config.seed and manifest["configuration"]["n_steps"] == 2
    assert manifest["study_counts"] == [2, 4] and manifest["assumptions"]
    assert (tmp_path / "figures/convergence.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
