"""Learner contracts for monte carlo."""

from __future__ import annotations

import numpy

from .config import ScenarioConfig
from .models import CustomerScheduleBank, MonteCarloResult
from .prices import generate_gbm_path
from .simulation import simulate_path
from .statistics import extract_path_metrics, summarize_scenario


# Simulate and summarize one configuration over supplied market paths.
def run_monte_carlo(
    config: ScenarioConfig,
    shock_matrix: numpy.ndarray,
    customer_schedules: CustomerScheduleBank | None = None,
) -> MonteCarloResult:
    """
    PURPOSE:
        Simulate and summarize one configuration over supplied market paths.

    THEORY:
        Each shock row drives one GBM path and one stateful AMM simulation with its
        matching optional order schedule.

    PARAMETERS:
        config (ScenarioConfig). Model configuration with units defined in config.py.
        shock_matrix (numpy.ndarray). Paths × steps matrix of dimensionless standard-
        normal shocks.
        customer_schedules (CustomerScheduleBank | None). Optional schedules indexed by
        path and transition with USDC notionals.

    RETURNS:
        MonteCarloResult. MonteCarloResult with path metrics, summary and one detailed
        example.

    EXAMPLE:
        Two paths with one zero shock each, mu=sigma=0 and no customers yield two zero
        excess returns from a balanced pool.

    ASSUMPTIONS:
        Each bank row represents a market path, and fee policies share the same shocks.

    EDGE CASES:
        Shape must match (n_paths,n_steps); if enabled schedules must match both
        dimensions. Use no internally generated randomness.

    IMPLEMENTATION GUIDANCE:
        Store only one full path history.

    CHECKPOINT:
        07
    """
    shocks = numpy.asarray(shock_matrix)
    if shocks.shape != (config.n_paths, config.n_steps):
        raise ValueError("Shock bank must match the configured path and step counts.")
    if config.n_paths < 2:
        raise ValueError("Monte Carlo summaries require at least two paths.")
    if shocks.dtype.kind not in "iuf" or not numpy.isfinite(shocks).all():
        raise ValueError("Shock bank must contain finite real numbers.")
    if config.customer_flow_enabled:
        if customer_schedules is None or len(customer_schedules) != config.n_paths:
            raise ValueError("Customer flow requires one schedule per path.")
        if any(len(schedule) != config.n_steps for schedule in customer_schedules):
            raise ValueError("Customer schedules must match the configured step count.")
    else:
        customer_schedules = None

    metrics = []
    example_path = None
    for index, row in enumerate(shocks):
        if config.n_steps:
            prices = generate_gbm_path(
                config.initial_price_usdc_per_eth, config.mu, config.sigma, config.dt_years, row,
            )
        else:
            prices = numpy.array([config.initial_price_usdc_per_eth], dtype=numpy.float64)
        schedule = None if customer_schedules is None else customer_schedules[index]
        simulation = simulate_path(prices, config.initial_pool, config.fee_rate, schedule)
        metrics.append(extract_path_metrics(simulation))
        if example_path is None:
            example_path = simulation

    return MonteCarloResult(config, tuple(metrics), summarize_scenario(metrics), example_path)



def make_shock_bank(seed: int, n_paths: int, n_steps: int) -> numpy.ndarray:
    """Infrastructure: sample a reproducible float64 bank of standard normals."""
    if n_paths < 1 or n_steps < 0:
        raise ValueError("Shock banks require at least one path and nonnegative steps.")
    return numpy.random.default_rng(seed).standard_normal((n_paths, n_steps))
