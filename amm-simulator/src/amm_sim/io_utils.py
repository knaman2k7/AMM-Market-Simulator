"""Persist computed experiment outputs and their provenance."""

import csv
import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from .config import CustomerFlowConfig, ExperimentConfig, ScenarioConfig
from .models import GridResult

MODEL_ASSUMPTIONS = (
    "Constant-product ETH/USDC pool with retained input fees and fixed USDC value.",
    "One fixed-capital LP with full ownership.",
    "Exact GBM transitions observed at discrete calendar intervals.",
    "External market has unlimited depth and zero costs, spread or latency.",
    "Arbitrage precedes customer activity and follows each customer order.",
    "Optional exogenous customer participation is independent of the fee rate.",
    "No protocol fee distribution or concentrated liquidity.",
)


@dataclass(frozen=True)
class OutputDirectories:
    figures: Path
    tables: Path
    manifests: Path


def create_results_dirs(root: Path) -> OutputDirectories:
    directories = OutputDirectories(root / "figures", root / "tables", root / "manifests")
    for directory in (directories.figures, directories.tables, directories.manifests):
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def save_csv(target: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("At least one computed row is required.")
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(target: Path, document: Mapping[str, object]) -> None:
    with target.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_manifest(
    target: Path, experiment: str, config: ScenarioConfig | ExperimentConfig,
    *, customer_config: CustomerFlowConfig | None = None,
    study_counts: Sequence[int] | None = None,
) -> None:
    save_json(target, {
        "experiment": experiment,
        "seed": config.seed,
        "configuration": asdict(config),
        "customer_flow": asdict(customer_config) if customer_config else None,
        "study_counts": list(study_counts) if study_counts is not None else None,
        "python": platform.python_version(),
        "software": {name: version(name) for name in ("amm-simulator", "numpy", "scipy", "matplotlib")},
        "model": "constant-product-eth-usdc",
        "assumptions": MODEL_ASSUMPTIONS,
    })


def grid_rows(grid: GridResult) -> list[dict[str, object]]:
    rows = []
    for cell in grid.cells:
        config = cell.config
        summary = cell.summary
        excess = summary.excess_returns
        rows.append({
            "mode": grid.mode,
            "sigma": config.sigma,
            "fee_rate": config.fee_rate,
            "n_paths": config.n_paths,
            "horizon_days": config.horizon_days,
            "n_steps": config.n_steps,
            "mean_lp_return": summary.lp_returns.mean,
            "mean_hold_return": summary.hold_returns.mean,
            "mean_excess_return": excess.mean,
            "std_excess_return": excess.sample_std,
            "median_excess_return": excess.median,
            "p05_excess_return": excess.percentile_05,
            "p95_excess_return": excess.percentile_95,
            "ci95_lower": excess.ci95_lower,
            "ci95_upper": excess.ci95_upper,
            "probability_lp_outperforms": summary.probability_lp_outperforms,
            "mean_nominal_fees_usdc": summary.mean_nominal_fees_usdc,
            "mean_arbitrage_profit_usdc": summary.mean_arbitrage_profit_usdc,
            "mean_customer_volume_usdc": summary.mean_customer_volume_usdc,
            "mean_arbitrage_volume_usdc": summary.mean_arbitrage_volume_usdc,
            "mean_customer_trade_count": summary.mean_customer_trade_count,
            "mean_arbitrage_trade_count": summary.mean_arbitrage_trade_count,
        })
    return rows
