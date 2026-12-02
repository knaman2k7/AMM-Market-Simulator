"""Checkpoint 08: schedule-bank generation and customer-enabled path simulation.

Prerequisites: 01–07. Concepts: Poisson arrivals, marked notionals and event order.
Run: python -m pytest -q tests/test_checkpoint_08.py
"""

import numpy as np
import pytest

from amm_sim.config import CustomerFlowConfig, ScenarioConfig
from amm_sim.models import CustomerOrder, PoolState
from amm_sim.monte_carlo import run_monte_carlo
from amm_sim.order_flow import generate_customer_schedule_bank
from amm_sim.simulation import simulate_path


@pytest.mark.function("generate_customer_schedule_bank")
def test_schedule_distribution_and_repeatability() -> None:
    config = CustomerFlowConfig(8.0, 40.0, 90.0, 0.65)
    args = (config, 40, 50, 0.5)
    first = generate_customer_schedule_bank(*args, np.random.default_rng(23))
    assert first == generate_customer_schedule_bank(*args, np.random.default_rng(23))
    assert len(first) == 40 and all(len(path) == 50 for path in first)
    counts = [len(step) for path in first for step in path]
    orders = [order for path in first for step in path for order in step]
    assert np.mean(counts) == pytest.approx(4, abs=0.22)
    assert np.var(counts, ddof=1) == pytest.approx(4, abs=0.55)
    assert {order.side for order in orders} == {"BUY_ETH", "SELL_ETH"}
    assert all(40 <= order.notional_usdc <= 90 for order in orders)
    assert np.mean([order.notional_usdc for order in orders]) == pytest.approx(65, abs=0.9)
    assert np.mean([order.side == "BUY_ETH" for order in orders]) == pytest.approx(0.65, abs=0.025)


@pytest.mark.function("generate_customer_schedule_bank")
def test_zero_arrivals_and_steps() -> None:
    rng = np.random.default_rng(5)
    assert generate_customer_schedule_bank(CustomerFlowConfig(0), 2, 2, 1, rng) == [[[], []], [[], []]]
    assert generate_customer_schedule_bank(CustomerFlowConfig(), 2, 0, 1, rng) == [[], []]


@pytest.mark.across_functions
def test_customer_event_order(initial_pool: PoolState) -> None:
    schedule = [[CustomerOrder("BUY_ETH", 800), CustomerOrder("SELL_ETH", 500)]]
    result = simulate_path(np.array([2000., 2500.]), initial_pool, 0)
    assert result.snapshots[-1].cumulative.customer_trade_count == 0
    with_customers = simulate_path(np.array([2000., 2500.]), initial_pool, 0, schedule)
    trades = with_customers.trades
    assert [t.kind for t in trades] == ["ARBITRAGE", "CUSTOMER", "ARBITRAGE", "CUSTOMER", "ARBITRAGE"]
    assert [t.swap.direction for t in trades] == [
        "USDC_TO_ETH", "USDC_TO_ETH", "ETH_TO_USDC", "ETH_TO_USDC", "USDC_TO_ETH",
    ]
    assert all(t.step_index == 1 and t.external_price_usdc_per_eth == 2500 for t in trades)
    assert (trades[1].swap.amount_in, trades[3].swap.amount_in) == pytest.approx((800, 0.2), rel=1e-12)
    assert (trades[1].input_notional_usdc, trades[3].input_notional_usdc) == pytest.approx(
        (800, 500), rel=1e-12,
    )
    assert trades[1].arbitrage_profit_usdc == trades[3].arbitrage_profit_usdc == 0
    assert all(t.arbitrage_profit_usdc > 0 for t in trades[::2])
    for previous, current in zip(trades, trades[1:]):
        assert current.swap.state_before == previous.swap.state_after
    totals = with_customers.snapshots[-1].cumulative
    assert totals.customer_trade_count == 2 and totals.arbitrage_trade_count == 3
    assert totals.customer_volume_usdc == pytest.approx(1300, rel=1e-12)
    assert totals.arbitrage_volume_usdc == pytest.approx(sum(t.input_notional_usdc for t in trades[::2]), rel=1e-12)


@pytest.mark.across_functions
def test_customer_only_fee_accounting(initial_pool: PoolState) -> None:
    orders = [[CustomerOrder("BUY_ETH", 20), CustomerOrder("SELL_ETH", 20)]]
    result = simulate_path(np.array([2000., 2000.]), initial_pool, 0.003, orders)
    totals = result.snapshots[-1].cumulative
    assert [t.kind for t in result.trades] == ["CUSTOMER", "CUSTOMER"]
    assert totals.fees_usdc == pytest.approx(0.06, abs=1e-12)
    assert totals.fees_eth == pytest.approx(0.00003, abs=1e-12)
    assert totals.nominal_fees_usdc_at_execution == pytest.approx(0.12, abs=1e-12)
    assert totals.customer_volume_usdc == pytest.approx(40, rel=1e-12)
    assert totals.arbitrage_volume_usdc == 0


@pytest.mark.across_functions
def test_customer_scenario_uses_supplied_schedules() -> None:
    config = ScenarioConfig(mu=0, sigma=0, n_paths=2, n_steps=1, customer_flow_enabled=True)
    schedules = [[[CustomerOrder("BUY_ETH", 100)]], [[]]]
    result = run_monte_carlo(config, np.zeros((2, 1)), schedules)
    active, quiet = result.path_metrics
    assert active.customer_trade_count == 1 and quiet.customer_trade_count == 0
    assert active.customer_volume_usdc == pytest.approx(100, rel=1e-12)
    assert active.nominal_fees_usdc >= 0.3 - 1e-12 and quiet.nominal_fees_usdc == 0
    assert quiet.excess_return == 0
    assert result.summary.mean_customer_volume_usdc == pytest.approx(50, rel=1e-12)


@pytest.mark.function("run_monte_carlo")
def test_customer_scenario_rejects_missing_schedule() -> None:
    config = ScenarioConfig(mu=0, sigma=0, n_paths=2, n_steps=1, customer_flow_enabled=True)
    with pytest.raises(ValueError):
        run_monte_carlo(config, np.zeros((2, 1)), [[[]]])
