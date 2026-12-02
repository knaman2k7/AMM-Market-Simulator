"""Feed learner-computed data into the demo charts."""

from pathlib import Path

import numpy as np

from .arbitrage import execute_optimal_arbitrage
from .config import ScenarioConfig
from .lp import calculate_analytical_impermanent_loss
from .models import Direction
from .monte_carlo import make_shock_bank
from .plotting import (
    plot_activity, plot_arbitrage, plot_gbm, plot_il, plot_swap_curve, plot_wealth,
)
from .pool import calculate_spot_price, execute_exact_input_swap
from .prices import generate_gbm_path
from .simulation import simulate_path


def swap_curve(config: ScenarioConfig, figures: Path) -> None:
    direction: Direction = "ETH_TO_USDC"
    sizes = np.linspace(0.01, 5, 100).tolist()
    curves: list[list[float]] = []
    for fee in (0.0, config.fee_rate):
        curve = []
        for size in sizes:
            result = execute_exact_input_swap(config.initial_pool, direction, size, fee)
            if result.average_price_usdc_per_eth is None:
                raise ValueError("A positive demo input requires an average execution price.")
            curve.append(result.average_price_usdc_per_eth)
        curves.append(curve)
    plot_swap_curve(sizes, *curves, "ETH", figures / "swap-curve.png")


def arbitrage(config: ScenarioConfig, figures: Path) -> None:
    external = 2_500.0
    result = execute_optimal_arbitrage(config.initial_pool, external, config.fee_rate)
    plot_arbitrage(calculate_spot_price(config.initial_pool),
                   calculate_spot_price(result.state_after), external,
                   figures / "arbitrage.png")


def il(config: ScenarioConfig, figures: Path) -> None:
    ratios = np.geomspace(0.2, 5, 151).tolist()
    losses = [calculate_analytical_impermanent_loss(ratio) for ratio in ratios]
    plot_il(ratios, losses, figures / "il.png")


def _price_paths(config: ScenarioConfig, count: int) -> list[np.ndarray]:
    shocks = make_shock_bank(config.seed, count, config.n_steps)
    return [
        generate_gbm_path(config.initial_price_usdc_per_eth, config.mu, config.sigma,
                          config.dt_years, row)
        for row in shocks
    ]


def gbm(config: ScenarioConfig, figures: Path) -> None:
    paths = _price_paths(config, config.n_paths)
    plot_gbm(paths, config.horizon_days, figures / "gbm.png")


def wealth(config: ScenarioConfig, figures: Path) -> None:
    path, = _price_paths(config, 1)
    result = simulate_path(path, config.initial_pool, config.fee_rate)
    plot_wealth(result, figures / "wealth.png")
    plot_activity(result, figures / "activity.png")
