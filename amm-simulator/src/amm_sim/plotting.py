"""Render supplied results as PNG charts using a headless backend."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .models import ConvergenceRow, GridResult, SimulationResult, TimeStepRow


def _chart(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    return fig, ax


def save_figure(fig: Figure, target: Path) -> None:
    """Save and close a figure."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, format="png", dpi=160)
    finally:
        plt.close(fig)


def plot_swap_curve(
    sizes: Sequence[float], free: Sequence[float], charged: Sequence[float],
    input_asset: str, target: Path,
) -> None:
    fig, ax = _chart("Exact-input swap execution", f"Trade input ({input_asset})",
                     "Average price (USDC/ETH)")
    ax.plot(sizes, free, label="Fee-free")
    ax.plot(sizes, charged, label="With fee")
    ax.legend()
    save_figure(fig, target)


def plot_arbitrage(before: float, after: float, external: float, target: Path) -> None:
    fig, ax = _chart("Arbitrage correction", "Pool observation", "Price (USDC/ETH)")
    ax.plot(["Before", "After"], [before, after], marker="o", label="Pool spot")
    ax.axhline(external, linestyle="--", label="External price")
    ax.legend()
    save_figure(fig, target)


def plot_il(ratios: Sequence[float], losses: Sequence[float], target: Path) -> None:
    fig, ax = _chart("Analytical impermanent loss", "Final / initial price (ratio)",
                     "Wealth difference relative to hold (%)")
    ax.plot(ratios, losses)
    ax.axhline(0, color="0.4", linewidth=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, target)


def plot_gbm(
    paths: Sequence[np.ndarray], horizon_days: float, target: Path,
) -> None:
    fig, ax = _chart("External ETH price paths", "Time (calendar days)", "Price (USDC/ETH)")
    for index, path in enumerate(paths, start=1):
        ax.plot(np.linspace(0, horizon_days, len(path)), path, label=f"Path {index}")
    if len(paths) <= 8:
        ax.legend()
    save_figure(fig, target)


def plot_wealth(result: SimulationResult, target: Path) -> None:
    fig, ax = _chart("Liquidity provision versus holding", "Observation (step)",
                     "Marked wealth (USDC)")
    steps = [row.step_index for row in result.snapshots]
    ax.plot(steps, [row.lp_wealth_usdc for row in result.snapshots], label="LP")
    ax.plot(steps, [row.hold_wealth_usdc for row in result.snapshots], label="Hold")
    ax.legend()
    save_figure(fig, target)


def plot_excess_histogram(returns: Sequence[float], target: Path) -> None:
    fig, ax = _chart("Terminal excess returns", "LP return minus hold (percentage points)",
                     "Path count")
    ax.hist(np.asarray(returns) * 100, bins="auto")
    ax.axvline(0, color="0.3", linestyle="--")
    save_figure(fig, target)


def plot_heatmap(grid: GridResult, target: Path) -> None:
    fig, ax = _chart("Mean LP excess return", "Input fee (%)", "Annualized volatility (%)")
    fees = sorted({cell.config.fee_rate for cell in grid.cells})
    vols = sorted({cell.config.sigma for cell in grid.cells})
    values = np.full((len(vols), len(fees)), np.nan)
    for cell in grid.cells:
        values[vols.index(cell.config.sigma), fees.index(cell.config.fee_rate)] = (
            100 * cell.summary.excess_returns.mean
        )
    ax.grid(False)
    mesh = ax.imshow(values, aspect="auto", origin="lower", cmap="RdBu")
    ax.set_xticks(range(len(fees)), [f"{fee * 100:g}" for fee in fees])
    ax.set_yticks(range(len(vols)), [f"{vol * 100:g}" for vol in vols])
    fig.colorbar(mesh, ax=ax, label="Mean excess return (percentage points)")
    save_figure(fig, target)


def plot_activity(result: SimulationResult, target: Path) -> None:
    fig, ax = _chart("Cumulative fees and arbitrage profits", "Observation (step)",
                     "Execution-time value (USDC)")
    steps = [row.step_index for row in result.snapshots]
    ax.plot(steps, [row.cumulative.nominal_fees_usdc_at_execution for row in result.snapshots],
            label="Nominal retained fees")
    ax.plot(steps, [row.cumulative.arbitrage_profit_usdc for row in result.snapshots],
            label="Arbitrage profit")
    ax.legend()
    save_figure(fig, target)


def _plot_intervals(
    counts: Sequence[int], rows: Sequence[ConvergenceRow | TimeStepRow],
    title: str, xlabel: str, target: Path,
) -> None:
    fig, ax = _chart(title, xlabel, "Mean excess return (percentage points)")
    ax.plot(counts, [row.mean_excess_return * 100 for row in rows], "o-", label="Mean")
    ax.fill_between(counts, [row.ci95_lower * 100 for row in rows],
                    [row.ci95_upper * 100 for row in rows], alpha=0.25, label="95% CI")
    ax.legend()
    save_figure(fig, target)


def plot_convergence(rows: Sequence[ConvergenceRow], target: Path) -> None:
    _plot_intervals([row.n_paths for row in rows], rows, "Monte Carlo convergence",
                    "Sample size (paths)", target)


def plot_timestep(rows: Sequence[TimeStepRow], target: Path) -> None:
    _plot_intervals([row.n_steps for row in rows], rows, "Time-step sensitivity",
                    "Observation intervals over fixed horizon", target)
