"""Learner contracts for experiments."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral

import numpy

from .config import ExperimentConfig, ScenarioConfig
from .models import ConvergenceRow, CustomerScheduleBank, GridResult, TimeStepRow
from .monte_carlo import run_monte_carlo
from .statistics import summarize_distribution


# Evaluate every configured volatility and fee combination.
def run_fee_volatility_grid(
    config: ExperimentConfig,
    shock_matrix: numpy.ndarray,
    customer_schedules: CustomerScheduleBank | None = None,
) -> GridResult:
    """
    PURPOSE:
        Evaluate every configured volatility and fee combination.

    THEORY:
        Common shocks and optional schedules align the exogenous inputs across cells.

    PARAMETERS:
        config (ExperimentConfig). Model configuration with units defined in config.py.
        shock_matrix (numpy.ndarray). Paths × steps matrix of dimensionless standard-
        normal shocks.
        customer_schedules (CustomerScheduleBank | None). Optional schedules indexed by
        path and transition with USDC notionals.

    RETURNS:
        GridResult. GridResult with scenario configurations, metrics and mode.

    EXAMPLE:
        Three volatilities and five fee tiers yield 15 cells.

    ASSUMPTIONS:
        The configured fees and volatilities are scenario inputs, with exogenous shocks
        shared across the grid.

    EDGE CASES:
        Require a bank matching configured path and step counts. Customer-enabled
        scenarios require supplied schedules.

    IMPLEMENTATION GUIDANCE:
        Preserve fee and volatility alongside each result.

    CHECKPOINT:
        07
    """
    if not config.volatility_levels or not config.fee_levels:
        raise ValueError("The grid requires at least one volatility and one fee.")
    base = ScenarioConfig(
        initial_pool=config.initial_pool,
        initial_price_usdc_per_eth=config.initial_price_usdc_per_eth,
        mu=config.mu,
        horizon_days=config.horizon_days,
        n_steps=config.n_steps,
        n_paths=config.n_paths,
        seed=config.seed,
        customer_flow_enabled=config.customer_flow_enabled,
    )
    cells = tuple(
        run_monte_carlo(replace(base, sigma=sigma, fee_rate=fee), shock_matrix, customer_schedules)
        for sigma in config.volatility_levels
        for fee in config.fee_levels
    )
    mode = "WITH_CUSTOMERS" if config.customer_flow_enabled else "ARBITRAGE_ONLY"
    return GridResult(mode, cells)


# Coarsen normal shocks on the same Brownian paths.
def aggregate_normal_shocks(
    fine_shocks: numpy.ndarray,
    aggregation_factor: int,
) -> numpy.ndarray:
    """
    PURPOSE:
        Coarsen normal shocks on the same Brownian paths.

    THEORY:
        Sum each aligned block of m shocks and divide by sqrt(m), preserving the
        Brownian increments when dt increases by m.

    PARAMETERS:
        fine_shocks (numpy.ndarray). Paths × fine steps bank of dimensionless normal
        shocks.
        aggregation_factor (int). Number of fine increments per coarse increment.

    RETURNS:
        numpy.ndarray. Float64 matrix with the same path count and fine_steps/m columns.

    EXAMPLE:
        [[1,1,1,1]] with factor 4 gives [[2]].

    ASSUMPTIONS:
        Fine-grid increments have equal duration and consecutive blocks are aligned.

    EDGE CASES:
        Require a finite 2D matrix and a positive integer factor dividing the fine step
        count.

    IMPLEMENTATION GUIDANCE:
        Keep path rows independent of each other.

    CHECKPOINT:
        09
    """
    shocks = numpy.asarray(fine_shocks)
    if shocks.ndim != 2 or shocks.dtype.kind not in "iuf" or not numpy.isfinite(shocks).all():
        raise ValueError("Fine shocks must be a finite real matrix.")
    if (isinstance(aggregation_factor, (bool, numpy.bool_))
            or not isinstance(aggregation_factor, Integral) or aggregation_factor <= 0):
        raise ValueError("Aggregation factor must be a positive integer.")
    n_paths, n_steps = shocks.shape
    if n_steps % aggregation_factor:
        raise ValueError("Aggregation factor must divide the fine step count.")
    blocks = shocks.reshape(n_paths, n_steps // aggregation_factor, aggregation_factor)
    return blocks.sum(axis=2, dtype=numpy.float64) / numpy.sqrt(aggregation_factor)


# Estimate sampling convergence on nested path samples.
def run_convergence_study(
    config: ScenarioConfig,
    shock_matrix: numpy.ndarray,
    path_counts: Sequence[int],
) -> tuple[ConvergenceRow, ...]:
    """
    PURPOSE:
        Estimate sampling convergence on nested path samples.

    THEORY:
        Each requested sample size uses a prefix of one shared bank and reports the
        excess-return mean and CI.

    PARAMETERS:
        config (ScenarioConfig). Model configuration with units defined in config.py.
        shock_matrix (numpy.ndarray). Paths × steps matrix of dimensionless standard-
        normal shocks.
        path_counts (Sequence[int]). Requested integer Monte Carlo sample sizes.

    RETURNS:
        tuple[ConvergenceRow, ...]. Convergence rows in request order, with return
        fractions.

    EXAMPLE:
        For 2 and 4 constant-price, zero-fee paths the rows have counts 2 and 4 with
        mean and bounds all zero.

    ASSUMPTIONS:
        The study measures sampling uncertainty with one fixed model and nested
        independent paths.

    EDGE CASES:
        Counts must be at least two and within the supplied bank. Preserve model
        settings.

    IMPLEMENTATION GUIDANCE:
        Vary sample size while keeping the underlying experiment fixed.

    CHECKPOINT:
        09
    """
    shocks = numpy.asarray(shock_matrix)
    if shocks.ndim != 2 or shocks.shape[1] != config.n_steps:
        raise ValueError("Shock bank must be a matrix with the configured step count.")
    counts = tuple(path_counts)
    for count in counts:
        if not isinstance(count, Integral) or not 2 <= count <= len(shocks):
            raise ValueError("Path counts must be integers between two and the bank size.")
    if not counts:
        return ()

    largest_count = max(counts)
    result = run_monte_carlo(replace(config, n_paths=largest_count), shocks[:largest_count])
    excess_returns = numpy.array([path.excess_return for path in result.path_metrics])
    rows = []
    for count in counts:
        summary = summarize_distribution(excess_returns[:count])
        rows.append(ConvergenceRow(count, summary.mean, summary.ci95_lower, summary.ci95_upper))
    return tuple(rows)


# Compare observation frequencies using aligned Brownian inputs.
def run_timestep_sensitivity(
    config: ScenarioConfig,
    fine_shock_matrix: numpy.ndarray,
    step_counts: Sequence[int],
) -> tuple[TimeStepRow, ...]:
    """
    PURPOSE:
        Compare observation frequencies using aligned Brownian inputs.

    THEORY:
        Coarsen the fine bank for each step count and hold calendar horizon fixed while
        changing dt.

    PARAMETERS:
        config (ScenarioConfig). Model configuration with units defined in config.py.
        fine_shock_matrix (numpy.ndarray). Paths × finest steps bank of dimensionless
        shocks.
        step_counts (Sequence[int]). Requested integer numbers of market observations
        after t=0.

    RETURNS:
        tuple[TimeStepRow, ...]. TimeStepRow tuple with observation counts, means and CI
        bounds in return fractions.

    EXAMPLE:
        On a 30-day constant-price balanced path, 30 and 120 steps both yield zero mean
        excess return.

    ASSUMPTIONS:
        Trade opportunities occur at discrete observation times and the Brownian path is
        shared.

    EDGE CASES:
        Use arbitrage-only mode and require each requested step count to divide the fine
        count. Aligned GBM endpoints agree even when AMM outcomes differ.

    IMPLEMENTATION GUIDANCE:
        Change observation frequency while preserving the Brownian path and horizon.

    CHECKPOINT:
        09
    """
    fine_shocks = numpy.asarray(fine_shock_matrix)
    if fine_shocks.ndim != 2 or fine_shocks.shape[0] != config.n_paths:
        raise ValueError("Fine shock bank must be a matrix with the configured path count.")
    fine_steps = fine_shocks.shape[1]
    counts = tuple(step_counts)
    for count in counts:
        if (isinstance(count, (bool, numpy.bool_)) or not isinstance(count, Integral)
                or not 1 <= count <= fine_steps or fine_steps % count):
            raise ValueError("Each step count must be a positive integer dividing the fine step count.")

    rows = []
    for count in counts:
        shocks = aggregate_normal_shocks(fine_shocks, fine_steps // count)
        scenario = replace(config, n_steps=count, customer_flow_enabled=False)
        summary = run_monte_carlo(scenario, shocks).summary.excess_returns
        rows.append(TimeStepRow(count, summary.mean, summary.ci95_lower, summary.ci95_upper))
    return tuple(rows)
