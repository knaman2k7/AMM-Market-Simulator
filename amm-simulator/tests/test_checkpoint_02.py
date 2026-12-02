"""Checkpoint 02: quotes, execution, average prices, curve impact and input marks.

Prerequisite: 01. Concepts: retained input fees and constant-product pricing.
Run: python -m pytest -q tests/test_checkpoint_02.py
"""

import pytest

from amm_sim.models import Direction, PoolState, SwapResult
from amm_sim.pool import (
    calculate_average_execution_price, calculate_curve_price_impact,
    calculate_fee_value_usdc, calculate_input_notional_usdc, calculate_invariant,
    execute_exact_input_swap, quote_exact_input,
)


@pytest.mark.function("quote_exact_input")
@pytest.mark.parametrize("direction,amount,fee,expected", [
    ("ETH_TO_USDC", 1, 0, 1818.1818181818),
    ("ETH_TO_USDC", 1, 0.003, 1813.2217877603),
    ("USDC_TO_ETH", 100, 0.003, 0.0496027303890108),
])
def test_quote(initial_pool: PoolState, direction: Direction, amount: float,
               fee: float, expected: float) -> None:
    assert quote_exact_input(initial_pool, direction, amount, fee) == pytest.approx(expected, rel=1e-11)
    assert initial_pool == PoolState(10, 20_000)


@pytest.mark.function("execute_exact_input_swap")
@pytest.mark.parametrize("direction,amount,expected_out,expected_fee,reserves", [
    ("ETH_TO_USDC", 1, 1813.2217877603, 0.003, (11, 18186.7782122397)),
    ("USDC_TO_ETH", 100, 0.0496027303890108, 0.3, (9.95039726961099, 20100)),
])
def test_swap(initial_pool: PoolState, direction: Direction, amount: float, expected_out: float,
              expected_fee: float, reserves: tuple[float, float]) -> None:
    swap = execute_exact_input_swap(initial_pool, direction, amount, 0.003)
    assert swap.direction == direction
    assert swap.amount_in == amount
    assert swap.amount_out == pytest.approx(expected_out, rel=1e-11)
    assert swap.fee_in_input_asset == pytest.approx(expected_fee, rel=1e-12)
    assert swap.state_before == initial_pool == PoolState(10, 20_000)
    assert (swap.state_after.x_eth, swap.state_after.y_usdc) == pytest.approx(reserves, rel=1e-11), (
        "Fee-adjusted input was used as the actual reserve update."
    )


@pytest.fixture(params=[
    SwapResult(
        "ETH_TO_USDC", 1, 1813.2217877603, 0.003,
        PoolState(10, 20_000), PoolState(11, 18186.7782122397), 1813.2217877603,
    ),
    SwapResult(
        "USDC_TO_ETH", 100, 0.0496027303890108, 0.3,
        PoolState(10, 20_000), PoolState(9.95039726961099, 20100), 2016.01805416249,
    ),
], ids=["ETH_TO_USDC", "USDC_TO_ETH"])
def swap_example(request: pytest.FixtureRequest) -> SwapResult:
    return request.param


@pytest.mark.function("calculate_input_notional_usdc")
@pytest.mark.parametrize("price,eth_expected", [(2000, 2000), (2500, 2500)])
def test_input_notional(swap_example: SwapResult, price: float, eth_expected: float) -> None:
    expected = eth_expected if swap_example.direction == "ETH_TO_USDC" else 100
    assert calculate_input_notional_usdc(swap_example, price) == pytest.approx(expected, rel=1e-12)


@pytest.mark.function("calculate_fee_value_usdc")
@pytest.mark.parametrize("price,eth_expected", [(2000, 6), (2500, 7.5)])
def test_fee_value(swap_example: SwapResult, price: float, eth_expected: float) -> None:
    expected = eth_expected if swap_example.direction == "ETH_TO_USDC" else 0.3
    assert calculate_fee_value_usdc(swap_example, price) == pytest.approx(expected, rel=1e-12)


@pytest.mark.across_functions
@pytest.mark.parametrize("direction,amount,notional,fee_mark", [
    ("ETH_TO_USDC", 1, 2000, 6),
    ("USDC_TO_ETH", 100, 100, 0.3),
])
def test_mark_executed_swap(initial_pool: PoolState, direction: Direction, amount: float,
                            notional: float, fee_mark: float) -> None:
    swap = execute_exact_input_swap(initial_pool, direction, amount, 0.003)
    assert calculate_input_notional_usdc(swap, 2000) == pytest.approx(notional, rel=1e-12)
    assert calculate_fee_value_usdc(swap, 2000) == pytest.approx(fee_mark, rel=1e-12)


@pytest.mark.function("quote_exact_input")
@pytest.mark.parametrize("direction", ["ETH_TO_USDC", "USDC_TO_ETH"])
def test_zero_quote(initial_pool: PoolState, direction: Direction) -> None:
    assert quote_exact_input(initial_pool, direction, 0, 0.003) == 0


@pytest.mark.function("execute_exact_input_swap")
@pytest.mark.parametrize("direction", ["ETH_TO_USDC", "USDC_TO_ETH"])
def test_zero_swap(initial_pool: PoolState, direction: Direction) -> None:
    swap = execute_exact_input_swap(initial_pool, direction, 0, 0.003)
    assert swap.state_after == initial_pool
    assert swap.amount_out == swap.fee_in_input_asset == 0
    assert swap.average_price_usdc_per_eth is None


@pytest.mark.across_functions
@pytest.mark.parametrize("direction,amount", [("ETH_TO_USDC", 4), ("USDC_TO_ETH", 4000)])
def test_invariant_after_trade(initial_pool: PoolState, direction: Direction, amount: float) -> None:
    before = calculate_invariant(initial_pool)
    free = execute_exact_input_swap(initial_pool, direction, amount, 0)
    charged = execute_exact_input_swap(initial_pool, direction, amount, 0.003)
    assert calculate_invariant(free.state_after) == pytest.approx(before, rel=1e-12)
    assert calculate_invariant(charged.state_after) > before


@pytest.mark.function("calculate_average_execution_price")
@pytest.mark.parametrize("direction,input_amount,output_amount,price", [
    ("ETH_TO_USDC", 1, 1818.1818181818, 1818.1818181818),
    ("USDC_TO_ETH", 100, 0.0496027303890108, 2016.01805416249),
])
def test_average_execution_price(direction: Direction, input_amount: float,
                                 output_amount: float, price: float) -> None:
    assert calculate_average_execution_price(direction, input_amount, output_amount) == pytest.approx(
        price, rel=1e-12,
    )


@pytest.mark.function("calculate_average_execution_price")
@pytest.mark.parametrize("direction", ["ETH_TO_USDC", "USDC_TO_ETH"])
@pytest.mark.parametrize("input_amount,output_amount", [(0, 1), (1, 0)])
def test_undefined_execution_price(direction: Direction, input_amount: float, output_amount: float) -> None:
    with pytest.raises(ValueError):
        calculate_average_execution_price(direction, input_amount, output_amount)


@pytest.mark.function("calculate_curve_price_impact")
@pytest.mark.parametrize("direction,amount,impact", [
    ("ETH_TO_USDC", 1, 0.0909090909091), ("USDC_TO_ETH", 2000, 0.10),
])
def test_curve_only_impact(initial_pool: PoolState, direction: Direction,
                           amount: float, impact: float) -> None:
    assert calculate_curve_price_impact(initial_pool, direction, 0) == 0
    actual = calculate_curve_price_impact(initial_pool, direction, amount)
    assert actual == pytest.approx(impact, rel=1e-10)
    assert calculate_curve_price_impact(initial_pool, direction, 2 * amount) > actual


@pytest.mark.function("execute_exact_input_swap")
@pytest.mark.parametrize("direction", ["ETH_TO_USDC", "USDC_TO_ETH"])
def test_large_valid_trade(initial_pool: PoolState, direction: Direction) -> None:
    state = execute_exact_input_swap(initial_pool, direction, 1e9, 0.003).state_after
    assert state.x_eth > 0 and state.y_usdc > 0


@pytest.mark.function("execute_exact_input_swap")
@pytest.mark.parametrize("amount,fee", [(-1, 0), (float("nan"), 0), (1, -0.1), (1, 1), (1, float("nan"))])
def test_invalid_swap(initial_pool: PoolState, amount: float, fee: float) -> None:
    with pytest.raises(ValueError):
        execute_exact_input_swap(initial_pool, "ETH_TO_USDC", amount, fee)


@pytest.mark.function("quote_exact_input")
@pytest.mark.parametrize("amount,fee", [(-1, 0), (float("nan"), 0), (1, -0.1), (1, 1), (1, float("nan"))])
def test_invalid_quote(initial_pool: PoolState, amount: float, fee: float) -> None:
    with pytest.raises(ValueError):
        quote_exact_input(initial_pool, "ETH_TO_USDC", amount, fee)
