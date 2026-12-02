"""Learner contracts for lp."""

from __future__ import annotations
import math

from .models import LiquidityChange, PnLBreakdown, PoolState

from .pool import validatePosValue, validateNNValue, validate_pool, calculate_invariant, calculate_spot_price

# Mark the entire pool at the external price.
def calculate_pool_value(
    state: PoolState,
    external_price_usdc_per_eth: float,
) -> float:
    """
    PURPOSE:
        Mark the entire pool at the external price.

    THEORY:
        V = x * P + y.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.

    RETURNS:
        float. Pool wealth in USDC.

    EXAMPLE:
        PoolState(10, 20000) at P=2500 gives 45000.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Require valid reserves and a positive finite external price.

    IMPLEMENTATION GUIDANCE:
        USDC is the numeraire.

    CHECKPOINT:
        01
    """

    validatePosValue(external_price_usdc_per_eth)
    validate_pool(state)

    return state.x_eth * external_price_usdc_per_eth + state.y_usdc


# Calculate fractional ownership of the pool.
def calculate_lp_share_fraction(
    owned_lp_tokens: float,
    total_lp_tokens: float,
) -> float:
    """
    PURPOSE:
        Calculate fractional ownership of the pool.

    THEORY:
        Ownership is owned LP tokens divided by total supply.

    PARAMETERS:
        owned_lp_tokens (float). Owned quantity in LP tokens.
        total_lp_tokens (float). Outstanding supply in LP tokens.

    RETURNS:
        float. Fraction from 0 to 1.

    EXAMPLE:
        250 of 1000 LP tokens gives 0.25.

    ASSUMPTIONS:
        LP tokens represent proportional claims on actual reserves.

    EDGE CASES:
        Require positive finite supply and finite ownership between zero and supply.

    IMPLEMENTATION GUIDANCE:
        Both inputs use the same token units.

    CHECKPOINT:
        04
    """

    validateNNValue(owned_lp_tokens)
    validatePosValue(total_lp_tokens)

    return owned_lp_tokens / total_lp_tokens
    


# Set the initial LP share supply.
def calculate_initial_lp_supply(
    state: PoolState,
) -> float:
    """
    PURPOSE:
        Set the initial LP share supply.

    THEORY:
        Use the convention L0 = sqrt(x*y).

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.

    RETURNS:
        float. Initial supply in LP tokens.

    EXAMPLE:
        PoolState(10, 20000) gives about 447.2135955 tokens.

    ASSUMPTIONS:
        Initial supply is a share convention, with no minimum locked liquidity.

    EDGE CASES:
        Require valid positive finite reserves.

    IMPLEMENTATION GUIDANCE:
        The scale is a convention for shares.

    CHECKPOINT:
        04
    """

    return math.sqrt(calculate_invariant(state))


# Add reserves in their current proportion and mint shares.
def deposit_proportional_liquidity(
    state: PoolState,
    total_lp_supply: float,
    relative_increase: float,
) -> LiquidityChange:
    """
    PURPOSE:
        Add reserves in their current proportion and mint shares.

    THEORY:
        Both reserves grow by factor (1+a); minted shares equal a times existing supply.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        total_lp_supply (float). Current supply in LP tokens.
        relative_increase (float). Fractional increase in both reserves.

    RETURNS:
        LiquidityChange. LiquidityChange with positive deposited flows in native tokens.

    EXAMPLE:
        At (10, 20000) and 400 shares, a=0.5 gives (15, 30000), 200 minted and 600
        total.

    ASSUMPTIONS:
        The deposit adds both assets in the current reserve ratio. The pool charges no
        deposit fee.

    EDGE CASES:
        Zero increase is a no-op. Require valid state, positive finite supply and finite
        nonnegative increase.

    IMPLEMENTATION GUIDANCE:
        Confirm that the deposit leaves the spot unchanged.

    CHECKPOINT:
        04
    """

    increase = 1+relative_increase

    return LiquidityChange(
        PoolState(state.x_eth * increase, state.y_usdc * increase),
        total_lp_supply * increase,
        total_lp_supply * relative_increase,
        0,
        state.x_eth * relative_increase,
        state.y_usdc * relative_increase
    )


# Remove a proportional claim and burn shares.
def withdraw_lp_tokens(
    state: PoolState,
    total_lp_supply: float,
    tokens_to_burn: float,
) -> LiquidityChange:
    """
    PURPOSE:
        Remove a proportional claim and burn shares.

    THEORY:
        Burning b out of supply L removes fraction b/L of each reserve.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        total_lp_supply (float). Current supply in LP tokens.
        tokens_to_burn (float). Quantity to burn in LP tokens.

    RETURNS:
        LiquidityChange. LiquidityChange with negative signed outflows in native tokens.

    EXAMPLE:
        At (15, 30000) with supply 600, burning 200 leaves (10, 20000) and supply 400.

    ASSUMPTIONS:
        Shares redeem pro rata at the current reserves, with no withdrawal fee.

    EDGE CASES:
        Reject nonfinite or negative burns and any withdrawal exhausting the pool.

    IMPLEMENTATION GUIDANCE:
        Track the sign of the pool flows.

    CHECKPOINT:
        04
    """

    if tokens_to_burn >= total_lp_supply:
        raise ValueError

    share = calculate_lp_share_fraction(tokens_to_burn, total_lp_supply)
    relative_decrease = 1 - share

    return LiquidityChange(
        PoolState(state.x_eth * relative_decrease, state.y_usdc * relative_decrease),
        total_lp_supply - tokens_to_burn,
        0,
        tokens_to_burn,
        -state.x_eth * share,
        -state.y_usdc * share
    )


# Value one LP’s claim at the current external price.
def calculate_lp_position_value(
    state: PoolState,
    ownership_fraction: float,
    external_price_usdc_per_eth: float,
) -> float:
    """
    PURPOSE:
        Value one LP’s claim at the current external price.

    THEORY:
        Multiply marked whole-pool wealth by the ownership fraction.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        ownership_fraction (float). Fraction of total LP tokens owned.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.

    RETURNS:
        float. Position value in USDC.

    EXAMPLE:
        At (10, 20000), fraction 0.25 and P=2500 give 11250 USDC.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Require fraction in [0,1], valid pool and valid external price.

    IMPLEMENTATION GUIDANCE:
        Reuse whole-pool valuation.

    CHECKPOINT:
        04
    """

    validate_pool(state)
    validateNNValue(ownership_fraction)
    if ownership_fraction >= 1:
        raise ValueError
    validatePosValue(external_price_usdc_per_eth)

    return ownership_fraction * (state.x_eth * external_price_usdc_per_eth + state.y_usdc)
    


# Mark the original asset quantities at today’s price.
def calculate_hold_value(
    initial_state: PoolState,
    external_price_usdc_per_eth: float,
) -> float:
    """
    PURPOSE:
        Mark the original asset quantities at today’s price.

    THEORY:
        V_hold = initial_x * P + initial_y.

    PARAMETERS:
        initial_state (PoolState). Initial PoolState holding ETH and USDC quantities.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.

    RETURNS:
        float. Holding benchmark in USDC.

    EXAMPLE:
        Initial (10, 20000) at P=2500 gives 45000 USDC.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Both reserves and the external price must be valid.

    IMPLEMENTATION GUIDANCE:
        Keep the original token quantities fixed.

    CHECKPOINT:
        04
    """

    return calculate_pool_value(initial_state, external_price_usdc_per_eth)


# Measure simple return on invested capital.
def calculate_simple_return(
    final_value: float,
    initial_value: float,
) -> float:
    """
    PURPOSE:
        Measure simple return on invested capital.

    THEORY:
        Return is final value divided by initial value minus one.

    PARAMETERS:
        final_value (float). Ending portfolio wealth in USDC.
        initial_value (float). Starting capital in USDC.

    RETURNS:
        float. Dimensionless return fraction.

    EXAMPLE:
        44000 on 40000 gives 0.10.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Require finite values, positive initial capital and nonnegative final wealth.

    IMPLEMENTATION GUIDANCE:
        A flat portfolio has zero return.

    CHECKPOINT:
        04
    """

    validateNNValue(initial_value)

    return (final_value/initial_value) - 1


# Compare returns using common initial capital.
def calculate_excess_return(
    lp_value: float,
    hold_value: float,
    initial_value: float,
) -> float:
    """
    PURPOSE:
        Compare returns using common initial capital.

    THEORY:
        Excess return is (LP wealth minus hold wealth) divided by initial capital.

    PARAMETERS:
        lp_value (float). Current pool wealth in USDC.
        hold_value (float). Current holding benchmark wealth in USDC.
        initial_value (float). Starting capital in USDC.

    RETURNS:
        float. Difference in return fractions, multiplied by 100 for percentage points.

    EXAMPLE:
        44000 versus 45000 on 40000 gives -0.025.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Require finite nonnegative wealth and positive finite initial capital.

    IMPLEMENTATION GUIDANCE:
        Check the benchmark denominator.

    CHECKPOINT:
        04
    """

    validateNNValue(initial_value)

    return (lp_value - hold_value) / initial_value


# Measure LP wealth relative to current hold wealth.
def calculate_relative_to_hold(
    lp_value: float,
    hold_value: float,
) -> float:
    """
    PURPOSE:
        Measure LP wealth relative to current hold wealth.

    THEORY:
        Relative performance is LP wealth divided by hold wealth minus one.

    PARAMETERS:
        lp_value (float). Current pool wealth in USDC.
        hold_value (float). Current holding benchmark wealth in USDC.

    RETURNS:
        float. Dimensionless fraction relative to hold.

    EXAMPLE:
        44000 versus 45000 gives about -0.0222222222.

    ASSUMPTIONS:
        USDC is the reporting currency. Main experiments have one fixed-capital LP with
        full ownership.

    EDGE CASES:
        Require positive finite hold wealth and finite nonnegative LP wealth.

    IMPLEMENTATION GUIDANCE:
        Use current benchmark wealth as the denominator.

    CHECKPOINT:
        04
    """

    validateNNValue(hold_value)
    return (lp_value / hold_value) - 1


# Evaluate the fee-free impermanent loss benchmark.
def calculate_analytical_impermanent_loss(
    price_ratio: float,
) -> float:
    """
    PURPOSE:
        Evaluate the fee-free impermanent loss benchmark.

    THEORY:
        IL(r) = 2*sqrt(r)/(1+r) - 1 for a balanced, perfectly arbitraged constant-
        product pool.

    PARAMETERS:
        price_ratio (float). Terminal price divided by initial price, dimensionless.

    RETURNS:
        float. Dimensionless wealth difference relative to hold.

    EXAMPLE:
        r=1.25 gives about -0.0061920100 and r=2 gives about -0.0571909584.

    ASSUMPTIONS:
        The pool starts aligned to the external price, charges zero fee and ends
        perfectly arbitraged.

    EDGE CASES:
        Require positive finite price ratio. IL(1)=0 and reciprocal price moves give the
        same IL.

    IMPLEMENTATION GUIDANCE:
        Use this benchmark only within its assumptions.

    CHECKPOINT:
        04
    """

    return ((2*math.sqrt(price_ratio)) / (1+price_ratio)) - 1


# Find analytical terminal reserves on the initial fee-free curve.
def calculate_analytical_aligned_reserves(
    initial_state: PoolState,
    initial_external_price: float,
    final_external_price: float,
) -> PoolState:
    """
    PURPOSE:
        Find analytical terminal reserves on the initial fee-free curve.

    THEORY:
        With invariant k, aligned reserves are sqrt(k/P_final) ETH and sqrt(k*P_final)
        USDC.

    PARAMETERS:
        initial_state (PoolState). Initial PoolState holding ETH and USDC quantities.
        initial_external_price (float). Initial external mark in USDC/ETH.
        final_external_price (float). Terminal external mark in USDC/ETH.

    RETURNS:
        PoolState. Terminal PoolState in native units.

    EXAMPLE:
        Initial (10, 20000) at P=2000 and final P=2500 give about (8.94427191,
        22360.679775).

    ASSUMPTIONS:
        Zero fees and perfect arbitrage preserve the initial product and align terminal
        spot.

    EDGE CASES:
        Require valid finite positive prices and initial spot aligned to initial
        external price within tolerance.

    IMPLEMENTATION GUIDANCE:
        Check both invariant and terminal spot.

    CHECKPOINT:
        04
    """

    validatePosValue(initial_external_price)
    validatePosValue(final_external_price)
    if initial_external_price != calculate_spot_price(initial_state):
        raise ValueError

    invariant = calculate_invariant(initial_state)

    return PoolState(
        math.sqrt(invariant/final_external_price),
        math.sqrt(invariant*final_external_price)
    )


# Attribute marked wealth change to price movement and trading.
def calculate_pnl_breakdown(
    state_before: PoolState,
    price_before: float,
    state_after: PoolState,
    price_after: float,
) -> PnLBreakdown:
    """
    PURPOSE:
        Attribute marked wealth change to price movement and trading.

    THEORY:
        Price P&L uses prior ETH holdings times the price move. Trade P&L marks changes
        in both reserves at the new price.

    PARAMETERS:
        state_before (PoolState). PoolState before the price update, in ETH and USDC.
        price_before (float). External mark before the interval in USDC/ETH.
        state_after (PoolState). PoolState after trading, in ETH and USDC.
        price_after (float). External mark after the price update in USDC/ETH.

    RETURNS:
        PnLBreakdown. Price, trade and total P&L in USDC.

    EXAMPLE:
        From (10, 20000) at 2000 to (9, 22200) at 2500 gives price +5000, trade -300 and
        total +4700.

    ASSUMPTIONS:
        The external price updates before swaps. There are no deposits or withdrawals
        during the interval.

    EDGE CASES:
        Require valid states and prices. Components must reconcile with marked wealth
        change.

    IMPLEMENTATION GUIDANCE:
        Imagine remarking the original balances before trading.

    CHECKPOINT:
        04
    """

    price = state_before.x_eth * (price_after - price_before)
    trade = calculate_pool_value(state_after,price_after) - calculate_pool_value(state_before,price_after)
    total = price + trade

    return PnLBreakdown(
        price,
        trade,
        total
    )
