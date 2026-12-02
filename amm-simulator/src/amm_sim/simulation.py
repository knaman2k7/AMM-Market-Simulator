"""Learner contracts for simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy

from .arbitrage import execute_optimal_arbitrage
from .lp import (
    calculate_excess_return,
    calculate_hold_value,
    calculate_pnl_breakdown,
    calculate_pool_value,
    calculate_relative_to_hold,
    calculate_simple_return,
)
from .models import (
    CumulativeTotals, CustomerOrder, PoolState, SimulationResult,
    StepSnapshot, SwapResult, TradeKind, TradeRecord,
)

from .pool import (
    calculate_fee_value_usdc,
    calculate_input_notional_usdc,
    calculate_invariant,
    calculate_spot_price,
    execute_exact_input_swap,
)

# Record one executed AMM trade at its external market mark.
def create_trade_record(
    step_index: int,
    kind: TradeKind,
    swap: SwapResult,
    external_price_usdc_per_eth: float,
    arbitrage_profit_usdc: float = 0.0,
) -> TradeRecord:
    """
    PURPOSE:
        Record one executed AMM trade at its external market mark.

    THEORY:
        Track one AMM input notional and one nominal input fee mark per swap.

    PARAMETERS:
        step_index (int). Integer observation index, with 0 for the initial observation.
        kind (TradeKind). CUSTOMER or ARBITRAGE.
        swap (SwapResult). SwapResult with token amounts and reserve states.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        arbitrage_profit_usdc (float). Profit from both arbitrage legs, in USDC.

    RETURNS:
        TradeRecord. TradeRecord with USDC equivalents and native swap quantities.

    EXAMPLE:
        At step 1, a 1 ETH customer input with 0.003 ETH fee at 2000 has volume 2000 and
        nominal fee 6 USDC.

    ASSUMPTIONS:
        The external price is fixed within a step. All activity is attributed to AMM
        executions.

    EDGE CASES:
        Customer arbitrage profit is zero. The external offsetting leg contributes zero
        AMM volume.

    IMPLEMENTATION GUIDANCE:
        Reuse the swap reporting contracts.

    CHECKPOINT:
        06
    """

    return TradeRecord(
        step_index=step_index,
        kind=kind,
        swap=swap,
        external_price_usdc_per_eth=external_price_usdc_per_eth,
        input_notional_usdc=calculate_input_notional_usdc(swap, external_price_usdc_per_eth),
        nominal_fee_usdc_at_execution=calculate_fee_value_usdc(swap, external_price_usdc_per_eth),
        arbitrage_profit_usdc=arbitrage_profit_usdc if kind == "ARBITRAGE" else 0.0,
    )


# Accumulate activity and nominal fee reporting by trade kind.
def update_cumulative_totals(
    previous: CumulativeTotals,
    trade: TradeRecord,
) -> CumulativeTotals:
    """
    PURPOSE:
        Accumulate activity and nominal fee reporting by trade kind.

    THEORY:
        Add one count and input notional to its trade category, plus input-token fee and
        execution-time fee mark.

    PARAMETERS:
        previous (CumulativeTotals). Immutable cumulative activity before this trade.
        trade (TradeRecord). Executed trade record with volume and fee marks in USDC.

    RETURNS:
        CumulativeTotals. New immutable CumulativeTotals.

    EXAMPLE:
        Adding the 1 ETH customer order at P=2000 with fee 0.003 ETH to zero totals
        gives count 1, volume 2000 and fee mark 6.

    ASSUMPTIONS:
        The external price is fixed within a step. All activity is attributed to AMM
        executions.

    EDGE CASES:
        Preserve prior totals. Arbitrage profits belong to arbitrage trades.

    IMPLEMENTATION GUIDANCE:
        Keep token fee totals distinct from marked equivalents.

    CHECKPOINT:
        06
    """

    is_arbitrage = trade.kind == "ARBITRAGE"
    is_eth_input = trade.swap.direction == "ETH_TO_USDC"
    volume = trade.input_notional_usdc
    fee = trade.swap.fee_in_input_asset

    return CumulativeTotals(
        customer_trade_count=previous.customer_trade_count + int(not is_arbitrage),
        arbitrage_trade_count=previous.arbitrage_trade_count + int(is_arbitrage),
        customer_volume_usdc=previous.customer_volume_usdc + (0.0 if is_arbitrage else volume),
        arbitrage_volume_usdc=previous.arbitrage_volume_usdc + (volume if is_arbitrage else 0.0),
        fees_eth=previous.fees_eth + (fee if is_eth_input else 0.0),
        fees_usdc=previous.fees_usdc + (0.0 if is_eth_input else fee),
        nominal_fees_usdc_at_execution=previous.nominal_fees_usdc_at_execution
        + trade.nominal_fee_usdc_at_execution,
        arbitrage_profit_usdc=previous.arbitrage_profit_usdc
        + (trade.arbitrage_profit_usdc if is_arbitrage else 0.0),
    )


# Capture marked reserves, returns and activity at one observation.
def create_snapshot(
    step_index: int,
    pool: PoolState,
    external_price_usdc_per_eth: float,
    initial_pool: PoolState,
    initial_capital_usdc: float,
    cumulative: CumulativeTotals,
    price_pnl_this_step_usdc: float,
    trade_pnl_this_step_usdc: float,
) -> StepSnapshot:
    """
    PURPOSE:
        Capture marked reserves, returns and activity at one observation.

    THEORY:
        LP and hold wealth use external P; spot and invariant use actual reserves.
        Returns use common initial capital.

    PARAMETERS:
        step_index (int). Integer observation index, with 0 for the initial observation.
        pool (PoolState). Current PoolState in ETH and USDC.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        initial_pool (PoolState). Original PoolState in ETH and USDC.
        initial_capital_usdc (float). Common starting capital in USDC.
        cumulative (CumulativeTotals). Totals through this observation, including native
        fees and USDC marks.
        price_pnl_this_step_usdc (float). USDC change in marked wealth from the price
        movement.
        trade_pnl_this_step_usdc (float). USDC change in marked wealth from trades.

    RETURNS:
        StepSnapshot. StepSnapshot with USDC wealth and P&L and dimensionless returns.

    EXAMPLE:
        At step 0, (10, 20000) at P=2000 on capital 40000 gives both wealths 40000 and
        zero returns.

    ASSUMPTIONS:
        The external price is fixed within a step. All activity is attributed to AMM
        executions.

    EDGE CASES:
        Initial activity and P&L are zero; nominal fees are already embedded in pool
        balances.

    IMPLEMENTATION GUIDANCE:
        Reuse earlier valuation and return functions.

    CHECKPOINT:
        06
    """
    lp_wealth = calculate_pool_value(pool, external_price_usdc_per_eth)
    hold_wealth = calculate_hold_value(initial_pool, external_price_usdc_per_eth)

    return StepSnapshot(
        step_index=step_index,
        external_price_usdc_per_eth=external_price_usdc_per_eth,
        pool=pool,
        internal_price_usdc_per_eth=calculate_spot_price(pool),
        reserve_product=calculate_invariant(pool),
        lp_wealth_usdc=lp_wealth,
        hold_wealth_usdc=hold_wealth,
        lp_return=calculate_simple_return(lp_wealth, initial_capital_usdc),
        hold_return=calculate_simple_return(hold_wealth, initial_capital_usdc),
        excess_return=calculate_excess_return(lp_wealth, hold_wealth, initial_capital_usdc),
        relative_to_hold=calculate_relative_to_hold(lp_wealth, hold_wealth),
        cumulative=cumulative,
        price_pnl_this_step_usdc=price_pnl_this_step_usdc,
        trade_pnl_this_step_usdc=trade_pnl_this_step_usdc,
    )


# Run the AMM across a supplied path with optional customer orders.
def simulate_path(
    prices: numpy.ndarray,
    initial_pool: PoolState,
    fee_rate: float,
    orders_by_step: Sequence[Sequence[CustomerOrder]] | None = None,
) -> SimulationResult:
    """
    PURPOSE:
        Run the AMM across a supplied path with optional customer orders.

    THEORY:
        For each new external observation, check one arbitrage, then execute each
        customer order followed by one arbitrage check at the same P. BUY_ETH supplies
        the USDC notional in USDC. SELL_ETH supplies the USDC notional divided by P in
        ETH. Mark P&L after the interval.

    PARAMETERS:
        prices (numpy.ndarray). 1D array of N+1 prices in USDC/ETH.
        initial_pool (PoolState). Original PoolState in ETH and USDC.
        fee_rate (float). Retained fee fraction of the full input.
        orders_by_step (Sequence[Sequence[CustomerOrder]] | None). Optional lists of
        customer orders per transition, with USDC notionals.

    RETURNS:
        SimulationResult. SimulationResult with N+1 snapshots and executed trades in
        chronological order.

    EXAMPLE:
        Prices [2000] and pool (10, 20000) at fee 0 yield one snapshot and no trades.

    ASSUMPTIONS:
        The external price is fixed within a step. All activity is attributed to AMM
        executions.

    EDGE CASES:
        Require valid prices and exactly N order lists if supplied. None selects
        arbitrage-only. Carry reserves forward, preserve t=0 and use no RNG.

    IMPLEMENTATION GUIDANCE:
        Separate events within an interval from the final snapshot.

    CHECKPOINT:
        06
    """

    price_path = numpy.array(prices, dtype=float, copy=True)
    if (
        price_path.ndim != 1
        or price_path.size == 0
        or not numpy.isfinite(price_path).all()
        or (price_path <= 0).any()
    ):
        raise ValueError("prices must be a nonempty 1D path of positive finite values")
    if not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be in [0, 1)")
    if orders_by_step is not None and len(orders_by_step) != len(price_path) - 1:
        raise ValueError("orders_by_step must contain one order list per transition")

    pool = initial_pool
    previous_price = float(price_path[0])
    initial_capital = calculate_pool_value(initial_pool, previous_price)
    cumulative = CumulativeTotals(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    snapshots = [
        create_snapshot(
            0, pool, previous_price, initial_pool, initial_capital, cumulative, 0.0, 0.0
        )
    ]
    trades: list[TradeRecord] = []

    def record_trade(trade: TradeRecord) -> None:
        nonlocal pool, cumulative
        trades.append(trade)
        pool = trade.swap.state_after
        cumulative = update_cumulative_totals(cumulative, trade)

    def check_arbitrage(step_index: int, price: float) -> None:
        arbitrage = execute_optimal_arbitrage(pool, price, fee_rate)
        if arbitrage.swap is not None:
            record_trade(
                create_trade_record(
                    step_index, "ARBITRAGE", arbitrage.swap, price, arbitrage.profit_usdc
                )
            )

    for step_index, observation in enumerate(price_path[1:], start=1):
        price = float(observation)
        pool_before = pool
        check_arbitrage(step_index, price)
        orders = () if orders_by_step is None else orders_by_step[step_index - 1]
        for order in orders:
            if order.side == "BUY_ETH":
                swap = execute_exact_input_swap(
                    pool, "USDC_TO_ETH", order.notional_usdc, fee_rate
                )
            elif order.side == "SELL_ETH":
                swap = execute_exact_input_swap(
                    pool, "ETH_TO_USDC", order.notional_usdc / price, fee_rate
                )
            else:
                raise ValueError(f"Unknown customer order side {order.side!r}")
            record_trade(create_trade_record(step_index, "CUSTOMER", swap, price))
            check_arbitrage(step_index, price)

        pnl = calculate_pnl_breakdown(pool_before, previous_price, pool, price)
        snapshots.append(
            create_snapshot(
                step_index, pool, price, initial_pool, initial_capital, cumulative,
                pnl.price_pnl_usdc, pnl.trade_pnl_usdc,
            )
        )
        previous_price = price

    return SimulationResult(price_path, tuple(snapshots), tuple(trades))
