"""Checkpoint 03: direction, profit, optimal input and arbitrage execution.

Prerequisites: 01–02. Concepts: no-trade band, profit maximization and marked P&L.
Run: python -m pytest -q tests/test_checkpoint_03.py
"""

import pytest

from amm_sim.arbitrage import (
    calculate_arbitrage_profit, calculate_optimal_arbitrage_input,
    determine_arbitrage_direction, execute_optimal_arbitrage,
)
from amm_sim.lp import calculate_pool_value
from amm_sim.models import ArbitrageResult, Direction, PoolState
from amm_sim.pool import calculate_spot_price


@pytest.mark.function("determine_arbitrage_direction")
@pytest.mark.parametrize("price,expected", [
    (2500, "USDC_TO_ETH"), (1900, "ETH_TO_USDC"), (2002, None),
    (2000 * (1 - 0.003), None), (2000 / (1 - 0.003), None),
])
def test_direction(initial_pool: PoolState, price: float, expected: Direction | None) -> None:
    assert determine_arbitrage_direction(initial_pool, price, 0.003) == expected


@pytest.mark.function("calculate_arbitrage_profit")
def test_arbitrary_input_can_lose_money(initial_pool: PoolState) -> None:
    assert calculate_arbitrage_profit(initial_pool, "ETH_TO_USDC", 1, 2500, 0) == pytest.approx(
        -681.8181818182, abs=1e-8,
    )


@pytest.mark.function("calculate_optimal_arbitrage_input")
def test_impossible_direction(initial_pool: PoolState) -> None:
    assert calculate_optimal_arbitrage_input(initial_pool, "ETH_TO_USDC", 2500, 0.003) == 0


@pytest.mark.function("calculate_optimal_arbitrage_input")
def test_buy_eth_input(initial_pool: PoolState) -> None:
    amount = calculate_optimal_arbitrage_input(initial_pool, "USDC_TO_ETH", 2500, 0.003)
    assert amount == pytest.approx(2334.1159094946, rel=1e-10)


@pytest.mark.across_functions
def test_buy_eth_benchmark(initial_pool: PoolState) -> None:
    price, fee = 2500, 0.003
    amount = calculate_optimal_arbitrage_input(initial_pool, "USDC_TO_ETH", price, fee)
    result = execute_optimal_arbitrage(initial_pool, price, fee)
    assert result.executed and result.direction == "USDC_TO_ETH" and result.swap is not None
    assert result.input_amount == pytest.approx(amount, rel=1e-12)
    assert result.swap.amount_out == pytest.approx(1.04228141955, rel=1e-9)
    assert result.state_after.x_eth == pytest.approx(8.95771858045, rel=1e-9)
    assert result.state_after.y_usdc == pytest.approx(22334.11590949, rel=1e-9)
    assert calculate_spot_price(result.state_after) == pytest.approx(2493.28171106, rel=1e-9)
    assert result.profit_usdc == pytest.approx(271.587639386, rel=1e-9)
    change = calculate_pool_value(initial_pool, price) - calculate_pool_value(result.state_after, price)
    assert change == pytest.approx(result.profit_usdc, abs=1e-8)


@pytest.mark.across_functions
@pytest.mark.parametrize("price,direction", [(2500, "USDC_TO_ETH"), (1600, "ETH_TO_USDC")])
def test_optimal_against_nearby_trades(initial_pool: PoolState, price: float, direction: Direction) -> None:
    fee = 0.003
    amount = calculate_optimal_arbitrage_input(initial_pool, direction, price, fee)
    best = calculate_arbitrage_profit(initial_pool, direction, amount, price, fee)
    assert amount > 0 and best > 0
    for multiplier in (0.99, 1.01):
        assert best > calculate_arbitrage_profit(initial_pool, direction, multiplier * amount, price, fee)
    state = execute_optimal_arbitrage(initial_pool, price, fee).state_after
    spot = calculate_spot_price(state)
    assert spot * (1 - fee) - 1e-8 <= price <= spot / (1 - fee) + 1e-8, (
        "Post-arbitrage pool price remains outside the no-arbitrage band."
    )


@pytest.mark.function("execute_optimal_arbitrage")
def test_no_trade(initial_pool: PoolState) -> None:
    assert execute_optimal_arbitrage(initial_pool, 2002, 0.003) == ArbitrageResult(
        False, None, 0, 0, None, initial_pool,
    )


@pytest.mark.across_functions
@pytest.mark.parametrize("price", [1800, 2500])
def test_zero_fee_alignment(initial_pool: PoolState, price: float) -> None:
    state = execute_optimal_arbitrage(initial_pool, price, 0).state_after
    assert calculate_spot_price(state) == pytest.approx(price, rel=1e-12)
