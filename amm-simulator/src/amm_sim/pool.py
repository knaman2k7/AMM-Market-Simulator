"""Learner contracts for pool."""

from __future__ import annotations
from .models import Direction, PoolState, SwapResult
import math

# validates a non-negative and non-infinite value
def validateNNValue(val) -> None:
    if not ((val or val == 0) and val>=0 and val != math.inf):
        raise ValueError

# validates a positive and non-infinite value
def validatePosValue(val) -> None:
    validateNNValue(val)
    if val == 0:
        raise ValueError


# Validate the actual token reserves.
def validate_pool(state: PoolState) -> None:
    """
    PURPOSE:
        Validate the actual token reserves.

    THEORY:
        A constant-product pool requires two strictly positive finite reserves.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.

    RETURNS:
        None. None on success.

    EXAMPLE:
        PoolState(10, 20000) succeeds; PoolState(0, 20000) raises ValueError.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Reject zero, negatives, NaN and infinities with ValueError.

    IMPLEMENTATION GUIDANCE:
        Check each reserve independently.

    CHECKPOINT:
        01
    """
    validatePosValue(state.x_eth)
    validatePosValue(state.y_usdc)
    

# Compute the actual reserve product.
def calculate_invariant(state: PoolState) -> float:
    """
    PURPOSE:
        Compute the actual reserve product.

    THEORY:
        k = x * y.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.

    RETURNS:
        float. Reserve product in ETH·USDC.

    EXAMPLE:
        PoolState(10, 20000) gives 200000.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Require valid reserves.

    IMPLEMENTATION GUIDANCE:
        Use the actual balances.

    CHECKPOINT:
        01
    """
    validate_pool(state)
    return state.y_usdc * state.x_eth


# Find the pre-fee marginal ETH price.
def calculate_spot_price(state: PoolState) -> float:
    """
    PURPOSE:
        Find the pre-fee marginal ETH price.

    THEORY:
        The marginal price on xy=k is y/x.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.

    RETURNS:
        float. Spot in USDC/ETH.

    EXAMPLE:
        PoolState(10, 20000) gives 2000.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Require valid reserves.

    IMPLEMENTATION GUIDANCE:
        Check the orientation by cancelling units.

    CHECKPOINT:
        01
    """
    validate_pool(state)
    return state.y_usdc / state.x_eth


# Quote output for an exact input with no state change.
def quote_exact_input(
    state: PoolState,
    direction: Direction,
    amount_in: float,
    fee_rate: float,
) -> float:
    """
    PURPOSE:
        Quote output for an exact input with no state change.

    THEORY:
        With gamma=1-f, output is reserve_out * gamma*input / (reserve_in +
        gamma*input).

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        amount_in (float). Exact input amount in the input asset.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        float. Output in USDC for ETH input, and ETH for USDC input.

    EXAMPLE:
        PoolState(10, 20000), ETH_TO_USDC, input 1 and fee 0.003 give 1813.2217877603
        USDC.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Require a supported direction, valid state, finite nonnegative input and 0 <= f
        < 1. Zero gives zero.

    IMPLEMENTATION GUIDANCE:
        Identify the input and output reserves before applying the formula.

    CHECKPOINT:
        02
    """

    # validate inputs
    validate_pool(state)
    validateNNValue(amount_in)
    validateNNValue(fee_rate)
    if fee_rate >= 1:
        raise ValueError
    
    effective_amount_in = (1-fee_rate) * amount_in

    def findPrice(resIn: float, resOut: float):
        return (effective_amount_in * resOut) / (resIn + effective_amount_in)

    if direction == 'ETH_TO_USDC':
        return findPrice(state.x_eth, state.y_usdc)
    else:
        return findPrice(state.y_usdc, state.x_eth)


# Express average execution in a common quote currency.
def calculate_average_execution_price(
    direction: Direction,
    amount_in: float,
    amount_out: float,
) -> float:
    """
    PURPOSE:
        Express average execution in a common quote currency.

    THEORY:
        Average price is executed USDC divided by executed ETH, for either direction.

    PARAMETERS:
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        amount_in (float). Exact input amount in the input asset.
        amount_out (float). Executed output amount in the output asset.

    RETURNS:
        float. Average price in USDC/ETH.

    EXAMPLE:
        USDC_TO_ETH, 100 USDC in and 0.0496027303890108 ETH out give about 2016.018054.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Reject invalid direction and nonpositive or nonfinite amounts.

    IMPLEMENTATION GUIDANCE:
        Use the same quote orientation as spot.

    CHECKPOINT:
        02
    """

    validatePosValue(amount_in)
    validatePosValue(amount_out)

    if direction == 'ETH_TO_USDC':
        return amount_out/amount_in
    elif direction == 'USDC_TO_ETH':
        return amount_in/amount_out
    else:
        raise ValueError


# Measure price impact caused by the curve.
def calculate_curve_price_impact(
    state: PoolState,
    direction: Direction,
    amount_in: float,
) -> float:
    """
    PURPOSE:
        Measure price impact caused by the curve.

    THEORY:
        Use the fee-free average price divided by initial spot. The impact is one minus
        this ratio for ETH sales and the ratio minus one for ETH buys.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        amount_in (float). Exact input amount in the input asset.

    RETURNS:
        float. Nonnegative impact fraction.

    EXAMPLE:
        Selling 1 ETH into PoolState(10, 20000) gives 0.0909090909.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Zero input gives zero. Validate inputs and consider roundoff near zero.

    IMPLEMENTATION GUIDANCE:
        Reuse the fee-free quote.

    CHECKPOINT:
        02
    """

    validate_pool(state)
    validateNNValue(amount_in)

    if amount_in==0:
        return 0.0
    amount_out = quote_exact_input(state,direction,amount_in,0)
    
    average_price = calculate_average_execution_price(direction, amount_in, amount_out)
    marginal_price = calculate_spot_price(state)

    price_ratio = average_price / marginal_price

    if direction == "ETH_TO_USDC":
        return max(0.0, 1.0 - price_ratio)
    return max(0.0, price_ratio - 1.0)
        

# Apply an exact-input swap to actual reserves.
def execute_exact_input_swap(
    state: PoolState,
    direction: Direction,
    amount_in: float,
    fee_rate: float,
) -> SwapResult:
    """
    PURPOSE:
        Apply an exact-input swap to actual reserves.

    THEORY:
        The full input enters reserves, the quote leaves the output reserve, and the
        nominal fee is f times input.

    PARAMETERS:
        state (PoolState). PoolState holding actual ETH and USDC reserves.
        direction (Direction). ETH_TO_USDC or USDC_TO_ETH.
        amount_in (float). Exact input amount in the input asset.
        fee_rate (float). Retained fee fraction of the full input.

    RETURNS:
        SwapResult. A SwapResult with original and updated reserves, native token
        amounts and average price in USDC/ETH.

    EXAMPLE:
        Selling 1 ETH without fees into PoolState(10, 20000) leaves 11 ETH and about
        18181.818182 USDC.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Zero input is a no-op with average price None. Preserve positive reserves and
        the original state, even for large valid inputs.

    IMPLEMENTATION GUIDANCE:
        Keep quoted effective input distinct from the amount entering the pool.

    CHECKPOINT:
        02
    """

    amount_out = quote_exact_input(state, direction, amount_in, fee_rate)

    if direction == 'ETH_TO_USDC':
        newPoolState = PoolState(
            state.x_eth + amount_in,
            state.y_usdc - amount_out
        )
    else:
        newPoolState = PoolState(
            state.x_eth - amount_out,
            state.y_usdc + amount_in
        )

    if amount_in == 0:
        average_price = None
    else:
        average_price = calculate_average_execution_price(direction, amount_in, amount_out)

    return SwapResult(direction,amount_in,amount_out, fee_rate * amount_in, state, newPoolState, average_price)
    
    

# Measure the external value of the swap input.
def calculate_input_notional_usdc(
    swap: SwapResult,
    external_price_usdc_per_eth: float,
) -> float:
    """
    PURPOSE:
        Measure the external value of the swap input.

    THEORY:
        An ETH input is marked at P; a USDC input is already in the reporting currency.

    PARAMETERS:
        swap (SwapResult). SwapResult with token amounts and reserve states.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.

    RETURNS:
        float. Input notional in USDC.

    EXAMPLE:
        1 ETH in at P=2000 means 2000 USDC of volume.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Require a valid external price and swap direction. A zero input has zero
        notional.

    IMPLEMENTATION GUIDANCE:
        Ignore the output leg when counting volume.

    CHECKPOINT:
        02
    """

    if swap.direction == 'ETH_TO_USDC':
        return swap.amount_in * external_price_usdc_per_eth
    else:
        return swap.amount_in


# Mark the retained input fee at execution.
def calculate_fee_value_usdc(
    swap: SwapResult,
    external_price_usdc_per_eth: float,
) -> float:
    """
    PURPOSE:
        Mark the retained input fee at execution.

    THEORY:
        ETH fees use the external price and USDC fees use face value.

    PARAMETERS:
        swap (SwapResult). SwapResult with token amounts and reserve states.
        external_price_usdc_per_eth (float). External ETH mark in USDC/ETH.

    RETURNS:
        float. Nominal fee in USDC at execution.

    EXAMPLE:
        At P=2000, a 0.003 ETH fee is worth 6 USDC.

    ASSUMPTIONS:
        Quantities are continuously divisible and balances represent actual reserves.

    EDGE CASES:
        Require a valid price and direction. Zero fee reports zero.

    IMPLEMENTATION GUIDANCE:
        The marked fee is reporting data already reflected in reserves.

    CHECKPOINT:
        02
    """

    if swap.direction == 'ETH_TO_USDC':
        return swap.fee_in_input_asset * external_price_usdc_per_eth
    else:
        return swap.fee_in_input_asset
