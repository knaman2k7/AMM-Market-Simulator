"""Checkpoint 06: trade records, totals, snapshots and arbitrage-only paths.

Prerequisites: 01–04. Concepts: state continuity, fee accounting and P&L.
Run: python -m pytest -q tests/test_checkpoint_06.py
"""

import numpy as np
import pytest

from amm_sim.lp import calculate_analytical_aligned_reserves
from amm_sim.models import CumulativeTotals, PoolState, SwapResult, TradeRecord
from amm_sim.simulation import (
    create_snapshot, create_trade_record, simulate_path, update_cumulative_totals,
)


@pytest.fixture
def swap(initial_pool: PoolState) -> SwapResult:
    return SwapResult("ETH_TO_USDC", 1, 1813.2217877603, 0.003, initial_pool,
                      PoolState(11, 18186.7782122397), 1813.2217877603)


@pytest.mark.function("create_trade_record")
def test_trade_record(swap: SwapResult) -> None:
    record = create_trade_record(1, "ARBITRAGE", swap, 1800, 13.2217877603)
    assert record.step_index == 1 and record.kind == "ARBITRAGE"
    assert record.swap == swap and record.external_price_usdc_per_eth == 1800
    assert record.input_notional_usdc == pytest.approx(1800, rel=1e-12)
    assert record.nominal_fee_usdc_at_execution == pytest.approx(5.4, rel=1e-12)
    assert record.arbitrage_profit_usdc == pytest.approx(13.2217877603, rel=1e-12)


@pytest.mark.function("update_cumulative_totals")
def test_cumulative_totals(swap: SwapResult, zero_totals: CumulativeTotals) -> None:
    record = TradeRecord(1, "ARBITRAGE", swap, 1800, 1800, 5.4, 13.2217877603)
    totals = update_cumulative_totals(zero_totals, record)
    assert totals.arbitrage_trade_count == 1 and totals.customer_trade_count == 0
    assert totals.arbitrage_volume_usdc == pytest.approx(1800, rel=1e-12)
    assert totals.customer_volume_usdc == totals.fees_usdc == 0
    assert totals.fees_eth == pytest.approx(0.003, rel=1e-12)
    assert totals.nominal_fees_usdc_at_execution == pytest.approx(5.4, rel=1e-12)
    assert totals.arbitrage_profit_usdc == pytest.approx(13.2217877603, rel=1e-12)
    assert zero_totals == CumulativeTotals(0, 0, 0, 0, 0, 0, 0, 0)


@pytest.mark.function("create_snapshot")
def test_snapshot(initial_pool: PoolState, zero_totals: CumulativeTotals) -> None:
    snapshot = create_snapshot(1, PoolState(9, 22_000), 2500, initial_pool, 40_000,
                               zero_totals, 5000, -500)
    assert snapshot.step_index == 1 and snapshot.external_price_usdc_per_eth == 2500
    assert snapshot.internal_price_usdc_per_eth == pytest.approx(2444.444444444444, rel=1e-12)
    assert snapshot.reserve_product == pytest.approx(198_000, rel=1e-12)
    assert snapshot.lp_wealth_usdc == 44_500 and snapshot.hold_wealth_usdc == 45_000
    assert (snapshot.lp_return, snapshot.hold_return, snapshot.excess_return,
            snapshot.relative_to_hold) == pytest.approx((0.1125, 0.125, -0.0125, -1/90), abs=1e-12)
    assert snapshot.price_pnl_this_step_usdc == 5000 and snapshot.trade_pnl_this_step_usdc == -500


@pytest.mark.function("simulate_path")
def test_zero_transitions(initial_pool: PoolState, zero_totals: CumulativeTotals) -> None:
    result = simulate_path(np.array([2000.0]), initial_pool, 0.003)
    np.testing.assert_array_equal(result.price_path, [2000])
    assert len(result.snapshots) == 1 and result.trades == ()
    row = result.snapshots[0]
    assert row.step_index == 0 and row.pool == initial_pool and row.cumulative == zero_totals
    assert row.external_price_usdc_per_eth == row.internal_price_usdc_per_eth == 2000
    assert row.lp_wealth_usdc == row.hold_wealth_usdc == 40_000
    assert row.lp_return == row.hold_return == row.excess_return == row.relative_to_hold == 0
    assert row.price_pnl_this_step_usdc == row.trade_pnl_this_step_usdc == 0


@pytest.mark.across_functions
def test_fee_charging_path(initial_pool: PoolState) -> None:
    prices = np.array([2000., 2500., 2500., 1700.])
    result = simulate_path(prices, initial_pool, 0.003)
    np.testing.assert_array_equal(result.price_path, prices)
    assert len(result.snapshots) == len(prices)
    assert [trade.step_index for trade in result.trades] == [1, 3]
    assert [trade.swap.direction for trade in result.trades] == ["USDC_TO_ETH", "ETH_TO_USDC"]
    assert all(trade.kind == "ARBITRAGE" for trade in result.trades)
    _, first, quiet, last = result.snapshots
    assert first.cumulative.fees_usdc == pytest.approx(7.00234772848, abs=1e-9)
    assert first.lp_wealth_usdc == pytest.approx(44728.412360614, abs=1e-7), (
        "LP wealth appears to double-count retained fees."
    )
    assert first.hold_wealth_usdc == 45_000
    assert first.excess_return == pytest.approx(-0.00678969098465, abs=1e-10)
    assert quiet.pool == first.pool and quiet.cumulative == first.cumulative
    assert result.trades[-1].swap.state_before == quiet.pool
    assert last.cumulative.arbitrage_trade_count == 2 and last.cumulative.customer_trade_count == 0
    assert last.cumulative.nominal_fees_usdc_at_execution == pytest.approx(
        sum(t.nominal_fee_usdc_at_execution for t in result.trades), abs=1e-10,
    )
    for before, after in zip(result.snapshots, result.snapshots[1:]):
        assert after.lp_wealth_usdc - before.lp_wealth_usdc == pytest.approx(
            after.price_pnl_this_step_usdc + after.trade_pnl_this_step_usdc, abs=1e-8,
        )
    for after in (first, last):
        profit = sum(row.arbitrage_profit_usdc for row in result.trades if row.step_index == after.step_index)
        assert after.trade_pnl_this_step_usdc == pytest.approx(-profit, abs=1e-8)
    repeat = simulate_path(prices.copy(), initial_pool, 0.003)
    assert repeat.snapshots == result.snapshots and repeat.trades == result.trades


@pytest.mark.across_functions
@pytest.mark.parametrize("prices", [[2000., 2500.], [2000., 3500., 1500., 2500.]])
def test_fee_free_endpoint(initial_pool: PoolState, prices: list[float]) -> None:
    result = simulate_path(np.array(prices), initial_pool, 0)
    terminal = result.snapshots[-1]
    expected = calculate_analytical_aligned_reserves(initial_pool, 2000, 2500)
    assert terminal.pool.x_eth == pytest.approx(expected.x_eth, rel=1e-12)
    assert terminal.pool.y_usdc == pytest.approx(expected.y_usdc, rel=1e-12)
    assert terminal.lp_wealth_usdc == pytest.approx(44721.35955, abs=1e-5)
    assert terminal.cumulative.nominal_fees_usdc_at_execution == 0
