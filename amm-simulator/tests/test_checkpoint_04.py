"""Checkpoint 04: LP share accounting, benchmarks, returns, IL and P&L.

Prerequisites: 01–03. Concepts: proportional ownership and marked wealth.
Run: python -m pytest -q tests/test_checkpoint_04.py
"""

import pytest

from amm_sim import lp
from amm_sim.models import LiquidityChange, PoolState
from amm_sim.pool import calculate_spot_price


@pytest.mark.function("calculate_lp_share_fraction")
def test_share_fraction() -> None:
    assert lp.calculate_lp_share_fraction(250, 1000) == pytest.approx(0.25, abs=1e-12)


@pytest.mark.function("calculate_initial_lp_supply")
def test_initial_supply(initial_pool: PoolState) -> None:
    assert lp.calculate_initial_lp_supply(initial_pool) == pytest.approx(447.213595499958, rel=1e-12)


@pytest.mark.function("deposit_proportional_liquidity")
def test_deposit(initial_pool: PoolState) -> None:
    change = lp.deposit_proportional_liquidity(initial_pool, 400, 0.5)
    assert change == LiquidityChange(PoolState(15, 30_000), 600, 200, 0, 5, 10_000)
    assert calculate_spot_price(change.state_after) == pytest.approx(2000, rel=1e-12)


@pytest.mark.function("deposit_proportional_liquidity")
def test_zero_deposit(initial_pool: PoolState) -> None:
    assert lp.deposit_proportional_liquidity(initial_pool, 400, 0) == LiquidityChange(
        initial_pool, 400, 0, 0, 0, 0,
    )


@pytest.mark.function("withdraw_lp_tokens")
def test_withdrawal() -> None:
    change = lp.withdraw_lp_tokens(PoolState(15, 30_000), 600, 200)
    assert change.total_lp_supply_after == 400
    assert change.lp_tokens_burned == 200 and change.lp_tokens_minted == 0
    assert (change.state_after.x_eth, change.state_after.y_usdc) == pytest.approx((10, 20_000), rel=1e-12)
    assert (change.eth_flow_into_pool, change.usdc_flow_into_pool) == pytest.approx((-5, -10_000), rel=1e-12)


@pytest.mark.function("withdraw_lp_tokens")
@pytest.mark.parametrize("burn", [400, 401])
def test_exhausting_pool_is_rejected(initial_pool: PoolState, burn: float) -> None:
    with pytest.raises(ValueError):
        lp.withdraw_lp_tokens(initial_pool, 400, burn)


@pytest.mark.function("calculate_lp_position_value")
def test_position_value(initial_pool: PoolState) -> None:
    assert lp.calculate_lp_position_value(initial_pool, 0.25, 2500) == pytest.approx(11_250, rel=1e-12)


@pytest.mark.function("calculate_hold_value")
def test_hold_value(initial_pool: PoolState) -> None:
    assert lp.calculate_hold_value(initial_pool, 2500) == pytest.approx(45_000, rel=1e-12)


@pytest.mark.function("calculate_simple_return")
def test_simple_return() -> None:
    assert lp.calculate_simple_return(44_000, 40_000) == pytest.approx(0.10, abs=1e-12)


@pytest.mark.function("calculate_excess_return")
def test_excess_return() -> None:
    assert lp.calculate_excess_return(44_000, 45_000, 40_000) == pytest.approx(-0.025, abs=1e-12)


@pytest.mark.function("calculate_relative_to_hold")
def test_relative_to_hold() -> None:
    assert lp.calculate_relative_to_hold(44_000, 45_000) == pytest.approx(-0.02222222222222, abs=1e-12)


@pytest.mark.function("calculate_analytical_impermanent_loss")
@pytest.mark.parametrize("ratio,expected", [(1, 0), (1.25, -0.00619201000009), (2, -0.05719095841794)])
def test_impermanent_loss(ratio: float, expected: float) -> None:
    assert lp.calculate_analytical_impermanent_loss(ratio) == pytest.approx(expected, abs=1e-12)
    assert lp.calculate_analytical_impermanent_loss(1 / ratio) == pytest.approx(expected, abs=1e-12)


@pytest.mark.function("calculate_analytical_aligned_reserves")
def test_aligned_reserves(initial_pool: PoolState) -> None:
    state = lp.calculate_analytical_aligned_reserves(initial_pool, 2000, 2500)
    assert (state.x_eth, state.y_usdc) == pytest.approx((8.944271909999, 22360.679774998), rel=1e-11)


@pytest.mark.function("calculate_analytical_aligned_reserves")
def test_inconsistent_initial_price(initial_pool: PoolState) -> None:
    with pytest.raises(ValueError):
        lp.calculate_analytical_aligned_reserves(initial_pool, 2100, 2500)


@pytest.mark.across_functions
def test_aligned_wealth(initial_pool: PoolState) -> None:
    state = lp.calculate_analytical_aligned_reserves(initial_pool, 2000, 2500)
    assert lp.calculate_pool_value(state, 2500) == pytest.approx(44721.35955, abs=1e-5)


@pytest.mark.function("calculate_pnl_breakdown")
def test_pnl(initial_pool: PoolState) -> None:
    after = PoolState(9, 22_200)
    pnl = lp.calculate_pnl_breakdown(initial_pool, 2000, after, 2500)
    assert (pnl.price_pnl_usdc, pnl.trade_pnl_usdc, pnl.total_pnl_usdc) == pytest.approx(
        (5000, -300, 4700), abs=1e-10,
    )


@pytest.mark.across_functions
def test_pnl_matches_wealth_change(initial_pool: PoolState) -> None:
    after = PoolState(9, 22_200)
    pnl = lp.calculate_pnl_breakdown(initial_pool, 2000, after, 2500)
    assert pnl.total_pnl_usdc == pytest.approx(
        lp.calculate_pool_value(after, 2500) - lp.calculate_pool_value(initial_pool, 2000), abs=1e-10,
    )
