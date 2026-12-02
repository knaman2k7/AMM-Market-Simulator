"""Learner contracts for statistics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy

from .models import (
    DistributionSummary, PairedComparison, PathMetrics, ScenarioSummary, SimulationResult,
)


# Summarize the empirical distribution and estimate mean uncertainty.
def summarize_distribution(
    values: numpy.ndarray,
) -> DistributionSummary:
    """
    PURPOSE:
        Summarize the empirical distribution and estimate mean uncertainty.

    THEORY:
        Use sample standard deviation with ddof=1, empirical percentiles 5 and 95, and
        mean ± 1.96 times sample_std/sqrt(n).

    PARAMETERS:
        values (numpy.ndarray). 1D array of observations in common units.

    RETURNS:
        DistributionSummary. DistributionSummary in the input units, including count and
        CI bounds.

    EXAMPLE:
        [1,2,3,4,5] has mean 3, median 3 and sample std sqrt(2.5).

    ASSUMPTIONS:
        Use the normal approximation for the mean confidence interval.

    EDGE CASES:
        Require a finite numeric 1D array of at least two draws.

    IMPLEMENTATION GUIDANCE:
        Estimate uncertainty of the mean separately from dispersion of values.

    CHECKPOINT:
        07
    """
    values = numpy.asarray(values)
    if values.ndim != 1 or values.size < 2 or values.dtype.kind not in "iuf":
        raise ValueError("Expected a real one-dimensional sample of at least two values.")
    if not numpy.isfinite(values).all():
        raise ValueError("Sample values must be finite.")

    mean = float(numpy.mean(values, dtype=numpy.float64))
    sample_std = float(numpy.std(values, ddof=1, dtype=numpy.float64))
    p05, median, p95 = numpy.percentile(values.astype(numpy.float64), [5, 50, 95])
    margin = 1.96 * sample_std / numpy.sqrt(values.size)
    return DistributionSummary(
        n=values.size,
        mean=mean,
        sample_std=sample_std,
        median=float(median),
        percentile_05=float(p05),
        percentile_95=float(p95),
        ci95_lower=float(mean - margin),
        ci95_upper=float(mean + margin),
    )


# Collect terminal metrics from a simulated path.
def extract_path_metrics(
    simulation: SimulationResult,
) -> PathMetrics:
    """
    PURPOSE:
        Collect terminal metrics from a simulated path.

    THEORY:
        The final snapshot carries wealth, returns and accumulated activity.

    PARAMETERS:
        simulation (SimulationResult). One completed SimulationResult.

    RETURNS:
        PathMetrics. PathMetrics with USDC wealth and reporting, fractions and counts.

    EXAMPLE:
        A single snapshot at P=2000 with both wealths 40000 and zero totals yields final
        price 2000 and zero excess return, volume and fees.

    ASSUMPTIONS:
        Path observations are independent across paths. Paired comparisons align
        observations by path.

    EDGE CASES:
        A valid simulation includes the initial snapshot, even with zero transitions.

    IMPLEMENTATION GUIDANCE:
        Read recorded values directly.

    CHECKPOINT:
        07
    """
    final = simulation.snapshots[-1]
    totals = final.cumulative
    return PathMetrics(
        final_external_price=final.external_price_usdc_per_eth,
        final_lp_wealth_usdc=final.lp_wealth_usdc,
        final_hold_wealth_usdc=final.hold_wealth_usdc,
        lp_return=final.lp_return,
        hold_return=final.hold_return,
        excess_return=final.excess_return,
        relative_to_hold=final.relative_to_hold,
        nominal_fees_usdc=totals.nominal_fees_usdc_at_execution,
        arbitrage_profit_usdc=totals.arbitrage_profit_usdc,
        customer_volume_usdc=totals.customer_volume_usdc,
        arbitrage_volume_usdc=totals.arbitrage_volume_usdc,
        customer_trade_count=totals.customer_trade_count,
        arbitrage_trade_count=totals.arbitrage_trade_count,
    )


# Aggregate independent simulated paths.
def summarize_scenario(
    path_metrics: Sequence[PathMetrics],
) -> ScenarioSummary:
    """
    PURPOSE:
        Aggregate independent simulated paths.

    THEORY:
        Summarize LP, hold and excess returns, calculate the share strictly above zero
        excess return, and average trading totals.

    PARAMETERS:
        path_metrics (Sequence[PathMetrics]). PathMetrics aligned by simulation path.

    RETURNS:
        ScenarioSummary. ScenarioSummary with fractional returns and probabilities and
        USDC activity metrics.

    EXAMPLE:
        Two paths with excess returns 0.01 and 0.0 have mean excess 0.005 and
        outperformance probability 0.5.

    ASSUMPTIONS:
        Path observations are independent across paths. Paired comparisons align
        observations by path.

    EDGE CASES:
        Require at least two valid paths. Zero excess return is a tie.

    IMPLEMENTATION GUIDANCE:
        Reuse the distribution summary for each return series.

    CHECKPOINT:
        07
    """
    excess_returns = numpy.array([path.excess_return for path in path_metrics])
    excess_summary = summarize_distribution(excess_returns)
    return ScenarioSummary(
        lp_returns=summarize_distribution(numpy.array([path.lp_return for path in path_metrics])),
        hold_returns=summarize_distribution(numpy.array([path.hold_return for path in path_metrics])),
        excess_returns=excess_summary,
        probability_lp_outperforms=float(numpy.mean(excess_returns > 0)),
        mean_nominal_fees_usdc=float(numpy.mean([p.nominal_fees_usdc for p in path_metrics])),
        mean_arbitrage_profit_usdc=float(numpy.mean([p.arbitrage_profit_usdc for p in path_metrics])),
        mean_customer_volume_usdc=float(numpy.mean([p.customer_volume_usdc for p in path_metrics])),
        mean_arbitrage_volume_usdc=float(numpy.mean([p.arbitrage_volume_usdc for p in path_metrics])),
        mean_customer_trade_count=float(numpy.mean([p.customer_trade_count for p in path_metrics])),
        mean_arbitrage_trade_count=float(numpy.mean([p.arbitrage_trade_count for p in path_metrics])),
    )


# Compare strategies on aligned market paths.
def compare_paired_scenarios(
    proposed_excess_returns: numpy.ndarray,
    baseline_excess_returns: numpy.ndarray,
) -> PairedComparison:
    """
    PURPOSE:
        Compare strategies on aligned market paths.

    THEORY:
        For each pair, proposed excess minus baseline excess is one observation in the
        paired distribution.

    PARAMETERS:
        proposed_excess_returns (numpy.ndarray). Proposed strategy’s 1D dimensionless
        excess returns.
        baseline_excess_returns (numpy.ndarray). Baseline strategy’s 1D dimensionless
        excess returns.

    RETURNS:
        PairedComparison. PairedComparison in return fractions.

    EXAMPLE:
        Proposed [0.03,0.04], baseline [0.01,0.01] give mean difference 0.025.

    ASSUMPTIONS:
        The two strategies face identical exogenous paths in the same order.

    EDGE CASES:
        Require finite 1D inputs with equal length and at least two aligned
        observations.

    IMPLEMENTATION GUIDANCE:
        Use paired differences when estimating sampling uncertainty.

    CHECKPOINT:
        07
    """
    proposed = numpy.asarray(proposed_excess_returns)
    baseline = numpy.asarray(baseline_excess_returns)
    if proposed.ndim != 1 or proposed.shape != baseline.shape:
        raise ValueError("Paired returns must be one-dimensional and have the same length.")
    if proposed.dtype.kind not in "iuf" or baseline.dtype.kind not in "iuf":
        raise ValueError("Paired returns must contain real numbers.")
    if not numpy.isfinite(proposed).all() or not numpy.isfinite(baseline).all():
        raise ValueError("Paired returns must be finite.")

    summary = summarize_distribution(numpy.subtract(proposed, baseline, dtype=numpy.float64))
    return PairedComparison(
        n=summary.n,
        mean_difference=summary.mean,
        sample_std_difference=summary.sample_std,
        ci95_lower=summary.ci95_lower,
        ci95_upper=summary.ci95_upper,
    )


# Count paths where a fee policy removes underperformance.
def calculate_fee_policy_flip_rate(
    no_fee_paths: Sequence[PathMetrics],
    positive_fee_paths: Sequence[PathMetrics],
) -> float:
    """
    PURPOSE:
        Count paths where a fee policy removes underperformance.

    THEORY:
        A flip has no-fee excess below zero and positive-fee excess at least zero.

    PARAMETERS:
        no_fee_paths (Sequence[PathMetrics]). Baseline path metrics indexed by market
        path.
        positive_fee_paths (Sequence[PathMetrics]). Positive-fee path metrics in the
        same order.

    RETURNS:
        float. Fraction of aligned paths that flip.

    EXAMPLE:
        Baseline [-0.01,0], candidate [0,0.01] gives 0.5.

    ASSUMPTIONS:
        The fee policies share one set of market paths for a counterfactual comparison.

    EDGE CASES:
        Require equal nonempty aligned collections. A baseline tie is ineligible.

    IMPLEMENTATION GUIDANCE:
        Treat zero carefully at both boundaries.

    CHECKPOINT:
        07
    """
    n_paths = len(no_fee_paths)
    if n_paths == 0 or n_paths != len(positive_fee_paths):
        raise ValueError("Fee policy comparisons require equal nonempty path collections.")
    flips = sum(
        baseline.excess_return < 0 <= proposed.excess_return
        for baseline, proposed in zip(no_fee_paths, positive_fee_paths, strict=True)
    )
    return flips / n_paths
