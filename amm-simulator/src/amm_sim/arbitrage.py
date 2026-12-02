"""Learner contracts for arbitrage."""

from __future__ import annotations
import math

from .models import ArbitrageResult, Direction, PoolState
from .pool import calculate_spot_price, quote_exact_input, execute_exact_input_swap


# Identify the direction with a profitable marginal trade.
def determine_arbitrage_direction(
    state: PoolState,
    external_price_usdc_per_eth: float,
    fee_rate: float,
) -> Direction | None:
    """
    PURPOSE:
        Identify the direction with a profitable marginal trade.

    THEORY:
        For gamma=1-f, buy ETH above p/gamma and sell ETH below gamma*p.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        Direction | None. Swap direction or None within the inclusive band.

    EXAMPLE:
        At p=2000 and f=0.003, P=2500 gives USDC_TO_ETH, P=1900 gives ETH_TO_USDC, and
        P=2002 gives None.

    ASSUMPTIONS:
        The external market has unlimited depth at P and no fees, spread, latency or
        capital constraints.

    EDGE CASES:
        Require valid state, fee and price. Exact boundaries produce no trade.

    IMPLEMENTATION GUIDANCE:
        Compare the external price to each fee-adjusted marginal price.

    CHECKPOINT:
        03
    """

    marginal_price = calculate_spot_price(state)
    net_in = 1 - fee_rate

    if external_price_usdc_per_eth < marginal_price * net_in:
        return 'ETH_TO_USDC'
    elif external_price_usdc_per_eth <= marginal_price / net_in:
        return None
    else:
        return 'USDC_TO_ETH'
    


# Evaluate a candidate trade’s arbitrage profit.
def calculate_arbitrage_profit(
    state: PoolState,
    direction: Direction,
    amount_in: float,
    external_price_usdc_per_eth: float,
    fee_rate: float,
) -> float:
    """
    PURPOSE:
        Evaluate a candidate trade’s arbitrage profit.

    THEORY:
        Reuse the AMM quote. Mark the ETH leg at external P and subtract the acquisition
        cost from proceeds.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        amount_in (float). Exact input amount in the input asset.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        float. Arbitrage profit in USDC, possibly negative.

    EXAMPLE:
        With reserves (10, 20000), P=2500 and f=0, selling 1 ETH gives about -681.818182
        USDC.

    ASSUMPTIONS:
        The external market has unlimited depth at P and no fees, spread, latency or
        capital constraints.

    EDGE CASES:
        Zero input gives zero. The external market has infinite depth and zero costs.

    IMPLEMENTATION GUIDANCE:
        Account for both legs and quote only the AMM leg.

    CHECKPOINT:
        03
    """

    if direction == 'ETH_TO_USDC':
        cost = external_price_usdc_per_eth * amount_in
        revenue = quote_exact_input(state, direction, amount_in, fee_rate)
        return revenue - cost

    else:
        amount_out = quote_exact_input(state, direction, amount_in, fee_rate)
        revenue = amount_out * external_price_usdc_per_eth
        return revenue - amount_in



# Find the optimal continuous trade size in the supplied direction.
def calculate_optimal_arbitrage_input(
    state: PoolState,
    direction: Direction,
    external_price_usdc_per_eth: float,
    fee_rate: float,
) -> float:
    """
    PURPOSE:
        Find the optimal continuous trade size in the supplied direction.

    THEORY:
        For gamma=1-f, buying ETH has optimum (sqrt(P*x*gamma*y)-y)/gamma; selling ETH
        has optimum (sqrt(x*y*gamma/P)-x)/gamma when profitable.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        float. Optimal amount in the input token.

    EXAMPLE:
        At (10, 20000), P=2500 and f=0.003, USDC_TO_ETH needs about 2334.1159094946
        USDC.

    ASSUMPTIONS:
        The external market has unlimited depth at P and no fees, spread, latency or
        capital constraints.

    EDGE CASES:
        Return zero if the supplied direction is unprofitable, including the threshold.
        Validate state, direction, fee and price.

    IMPLEMENTATION GUIDANCE:
        Think about where marginal proceeds equal marginal costs.

    CHECKPOINT:
        03
    """

    net_input = 1 - fee_rate

    if direction == 'ETH_TO_USDC':
        optimal_input = (math.sqrt(state.x_eth * state.y_usdc * net_input / external_price_usdc_per_eth) - state.x_eth) / net_input
    else:
        optimal_input = (math.sqrt(external_price_usdc_per_eth * state.x_eth * state.y_usdc * net_input) - state.y_usdc) / net_input
    
    return max(0, optimal_input)   



# Execute a single profit-maximising AMM arbitrage.
def execute_optimal_arbitrage(
    state: PoolState,
    external_price_usdc_per_eth: float,
    fee_rate: float,
) -> ArbitrageResult:
    """
    PURPOSE:
        Execute a single profit-maximising AMM arbitrage.

    THEORY:
        The direction and optimum follow the fee-adjusted band and continuous trade
        objective. Post-trade spot uses actual updated reserves.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        ArbitrageResult. ArbitrageResult containing profit in USDC, native input
        quantity and optional swap.

    EXAMPLE:
        At (10, 20000), P=2500 and f=0.003, profit is 271.587639386 USDC and spot is
        about 2493.28171106 USDC/ETH.

    ASSUMPTIONS:
        The external market has unlimited depth at P and no fees, spread, latency or
        capital constraints.

    EDGE CASES:
        No trade means executed=False, direction=None, input=profit=0, swap=None and
        unchanged state.

    IMPLEMENTATION GUIDANCE:
        Reuse the direction, optimum, execution and profit contracts.

    CHECKPOINT:
        03
    """

    direction = determine_arbitrage_direction(state, external_price_usdc_per_eth, fee_rate)

    if direction is None:
        return ArbitrageResult(False,None,0,0,None,state)
    else:

        optimal_input = calculate_optimal_arbitrage_input(state, direction, external_price_usdc_per_eth, fee_rate)
        swap_result = execute_exact_input_swap(state, direction, optimal_input, fee_rate)
        profit = calculate_arbitrage_profit(state, direction, optimal_input, external_price_usdc_per_eth, fee_rate)

        return ArbitrageResult(True, direction, optimal_input, profit, swap_result, swap_result.state_after)
