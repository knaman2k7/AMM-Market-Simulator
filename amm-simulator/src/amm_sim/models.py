"""Shared data contracts for the ETH/USDC simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

from numpy import float64
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .config import ScenarioConfig

Direction = Literal["ETH_TO_USDC", "USDC_TO_ETH"]
CustomerSide = Literal["BUY_ETH", "SELL_ETH"]
TradeKind = Literal["CUSTOMER", "ARBITRAGE"]


@dataclass(frozen=True)
class PoolState:
    """Actual reserves in ETH and USDC."""

    x_eth: float
    y_usdc: float


@dataclass(frozen=True)
class SwapResult:
    """Exact-input execution. Amounts and fee use their respective token units."""

    direction: Direction
    amount_in: float
    amount_out: float
    fee_in_input_asset: float
    state_before: PoolState
    state_after: PoolState
    average_price_usdc_per_eth: float | None


@dataclass(frozen=True)
class ArbitrageResult:
    """Arbitrage outcome. Input is in the direction’s input asset."""

    executed: bool
    direction: Direction | None
    input_amount: float
    profit_usdc: float
    swap: SwapResult | None
    state_after: PoolState


@dataclass(frozen=True)
class LiquidityChange:
    """LP share supply change and signed ETH and USDC flows into the pool."""

    state_after: PoolState
    total_lp_supply_after: float
    lp_tokens_minted: float
    lp_tokens_burned: float
    eth_flow_into_pool: float
    usdc_flow_into_pool: float


@dataclass(frozen=True)
class PnLBreakdown:
    """Change in marked pool wealth attributed in USDC."""

    price_pnl_usdc: float
    trade_pnl_usdc: float
    total_pnl_usdc: float


@dataclass(frozen=True)
class CustomerOrder:
    """Customer side and external-market input notional in USDC."""

    side: CustomerSide
    notional_usdc: float


@dataclass(frozen=True)
class TradeRecord:
    """One AMM execution with USDC-denominated reporting values."""

    step_index: int
    kind: TradeKind
    swap: SwapResult
    external_price_usdc_per_eth: float
    input_notional_usdc: float
    nominal_fee_usdc_at_execution: float
    arbitrage_profit_usdc: float


@dataclass(frozen=True)
class CumulativeTotals:
    """Running counts, token fees and USDC-equivalent marks."""

    customer_trade_count: int
    arbitrage_trade_count: int
    customer_volume_usdc: float
    arbitrage_volume_usdc: float
    fees_eth: float
    fees_usdc: float
    nominal_fees_usdc_at_execution: float
    arbitrage_profit_usdc: float


@dataclass(frozen=True)
class StepSnapshot:
    """End-of-step state. Prices are USDC/ETH and returns are fractions."""

    step_index: int
    external_price_usdc_per_eth: float
    pool: PoolState
    internal_price_usdc_per_eth: float
    reserve_product: float
    lp_wealth_usdc: float
    hold_wealth_usdc: float
    lp_return: float
    hold_return: float
    excess_return: float
    relative_to_hold: float
    cumulative: CumulativeTotals
    price_pnl_this_step_usdc: float
    trade_pnl_this_step_usdc: float


@dataclass(frozen=True)
class SimulationResult:
    """External price observations and immutable histories of states and trades."""

    price_path: NDArray[float64]
    snapshots: tuple[StepSnapshot, ...]
    trades: tuple[TradeRecord, ...]


@dataclass(frozen=True)
class PathMetrics:
    """Terminal path data. Prices are USDC/ETH and returns are fractions."""

    final_external_price: float
    final_lp_wealth_usdc: float
    final_hold_wealth_usdc: float
    lp_return: float
    hold_return: float
    excess_return: float
    relative_to_hold: float
    nominal_fees_usdc: float
    arbitrage_profit_usdc: float
    customer_volume_usdc: float
    arbitrage_volume_usdc: float
    customer_trade_count: int
    arbitrage_trade_count: int


@dataclass(frozen=True)
class DistributionSummary:
    """Sample statistics and mean confidence interval in the input units."""

    n: int
    mean: float
    sample_std: float
    median: float
    percentile_05: float
    percentile_95: float
    ci95_lower: float
    ci95_upper: float


@dataclass(frozen=True)
class ScenarioSummary:
    """Return distributions, outperformance probability and mean activity."""

    lp_returns: DistributionSummary
    hold_returns: DistributionSummary
    excess_returns: DistributionSummary
    probability_lp_outperforms: float
    mean_nominal_fees_usdc: float
    mean_arbitrage_profit_usdc: float
    mean_customer_volume_usdc: float
    mean_arbitrage_volume_usdc: float
    mean_customer_trade_count: float
    mean_arbitrage_trade_count: float


@dataclass(frozen=True)
class MonteCarloResult:
    """Scenario output and at most one detailed representative path."""

    config: ScenarioConfig
    path_metrics: tuple[PathMetrics, ...]
    summary: ScenarioSummary
    example_path: SimulationResult | None


@dataclass(frozen=True)
class PairedComparison:
    """Statistics of aligned differences in return fractions."""

    n: int
    mean_difference: float
    sample_std_difference: float
    ci95_lower: float
    ci95_upper: float


@dataclass(frozen=True)
class GridResult:
    """Scenario cells indexed by their configurations."""

    mode: Literal["ARBITRAGE_ONLY", "WITH_CUSTOMERS"]
    cells: tuple[MonteCarloResult, ...]


@dataclass(frozen=True)
class ConvergenceRow:
    """Excess-return estimate and interval at one sample count."""

    n_paths: int
    mean_excess_return: float
    ci95_lower: float
    ci95_upper: float


@dataclass(frozen=True)
class TimeStepRow:
    """Excess-return estimate and interval at one observation frequency."""

    n_steps: int
    mean_excess_return: float
    ci95_lower: float
    ci95_upper: float


CustomerSchedule = list[list[CustomerOrder]]
CustomerScheduleBank = list[CustomerSchedule]
