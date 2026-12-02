"""Argparse entry points for demos and reproducible experiments."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import demos
from .config import (
    CONVERGENCE_COUNTS, DEFAULT_DEMO_PATHS, DEFAULT_PATHS, DEFAULT_SEED,
    DEFAULT_STEPS, TIMESTEP_COUNTS,
    CustomerFlowConfig, ExperimentConfig, ScenarioConfig,
)
from .experiments import run_convergence_study, run_fee_volatility_grid, run_timestep_sensitivity
from .io_utils import create_results_dirs, grid_rows, save_csv, save_manifest
from .monte_carlo import make_shock_bank
from .order_flow import generate_customer_schedule_bank
from .plotting import plot_convergence, plot_excess_histogram, plot_heatmap, plot_timestep


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ETH/USDC AMM demos and experiments.")
    groups = parser.add_subparsers(dest="group", required=True)
    commands = {
        "demo": {"swap-curve": 2, "arbitrage": 3, "il": 4, "gbm": 5, "wealth": 6},
        "experiment": {"grid": 7, "customers": 8, "convergence": 9, "timestep": 9},
    }
    for group, entries in commands.items():
        children = groups.add_parser(group).add_subparsers(dest="command", required=True)
        for name, checkpoint in entries.items():
            child = children.add_parser(name, help=f"Available after Checkpoint {checkpoint:02}")
            child.add_argument("--output-dir", type=Path, default=Path("results"))
            child.add_argument("--seed", type=int, default=DEFAULT_SEED)
            default_steps = max(TIMESTEP_COUNTS) if name == "timestep" else DEFAULT_STEPS
            child.add_argument("--n-steps", type=_positive_int, default=default_steps,
                               help="observation intervals (finest grid for timestep)")
            default_paths = DEFAULT_DEMO_PATHS if name == "gbm" else DEFAULT_PATHS
            if name == "convergence":
                default_paths = max(CONVERGENCE_COUNTS)
            child.add_argument("--n-paths", type=_positive_int, default=default_paths)
            if name == "convergence":
                child.add_argument("--path-counts", type=_positive_int, nargs="+")
            if name == "timestep":
                child.add_argument("--step-counts", type=_positive_int, nargs="+")
    return parser


def _run_grid(args: argparse.Namespace) -> None:
    customers = args.command == "customers"
    config = ExperimentConfig(n_steps=args.n_steps, n_paths=args.n_paths, seed=args.seed,
                              customer_flow_enabled=customers)
    shocks = make_shock_bank(config.seed, config.n_paths, config.n_steps)
    flow = CustomerFlowConfig() if customers else None
    schedules = None
    if flow is not None:
        rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(1,)))
        schedules = generate_customer_schedule_bank(
            flow, config.n_paths, config.n_steps, config.horizon_days / config.n_steps, rng,
        )
    grid = run_fee_volatility_grid(config, shocks, schedules)
    output = create_results_dirs(args.output_dir)
    name = args.command
    save_csv(output.tables / f"{name}.csv", grid_rows(grid))
    save_manifest(output.manifests / f"{name}.json", name, config, customer_config=flow)
    plot_heatmap(grid, output.figures / f"{name}-heatmap.png")
    representative = grid.cells[0]
    plot_excess_histogram([path.excess_return for path in representative.path_metrics],
                          output.figures / f"{name}-histogram.png")


def _run_study(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.command == "convergence":
        counts = args.path_counts
        if counts is None:
            counts = sorted({n for n in CONVERGENCE_COUNTS if n <= args.n_paths} | {args.n_paths})
        if min(counts) < 2 or max(counts) > args.n_paths:
            parser.error("path counts must lie between 2 and --n-paths")
        config = ScenarioConfig(seed=args.seed, n_paths=args.n_paths, n_steps=args.n_steps)
        shocks = make_shock_bank(config.seed, config.n_paths, config.n_steps)
        rows = run_convergence_study(config, shocks, counts)
        plot = plot_convergence
    else:
        counts = args.step_counts
        if counts is None:
            compatible = {count for count in TIMESTEP_COUNTS if args.n_steps % count == 0}
            counts = sorted(compatible | {args.n_steps})
        fine_steps = max(counts)
        if any(fine_steps % count for count in counts):
            parser.error("each requested step count must divide the largest count")
        config = ScenarioConfig(seed=args.seed, n_paths=args.n_paths, n_steps=fine_steps)
        shocks = make_shock_bank(config.seed, config.n_paths, fine_steps)
        rows = run_timestep_sensitivity(config, shocks, counts)
        plot = plot_timestep
    name = args.command
    output = create_results_dirs(args.output_dir)
    save_csv(output.tables / f"{name}.csv", [asdict(row) for row in rows])
    save_manifest(output.manifests / f"{name}.json", name, config, study_counts=counts)
    plot(rows, output.figures / f"{name}.png")


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.group == "demo":
        dispatch = {
            "swap-curve": demos.swap_curve, "arbitrage": demos.arbitrage, "il": demos.il,
            "gbm": demos.gbm, "wealth": demos.wealth,
        }
        config = ScenarioConfig(seed=args.seed, n_paths=args.n_paths, n_steps=args.n_steps)
        dispatch[args.command](config, args.output_dir / "figures")
    else:
        if args.n_paths < 2:
            parser.error("experiments require at least two paths")
        if args.command in {"grid", "customers"}:
            _run_grid(args)
        else:
            _run_study(args, parser)
