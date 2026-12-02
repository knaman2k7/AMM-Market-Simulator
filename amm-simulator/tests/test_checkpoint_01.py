"""Checkpoint 01: pool validation, invariant, spot and external valuation.

Prerequisites: none. Concepts: reserve units, finite inputs and mark-to-market.
Run: python -m pytest -q tests/test_checkpoint_01.py
"""

import pytest

from amm_sim.lp import calculate_pool_value
from amm_sim.models import PoolState
from amm_sim.pool import calculate_invariant, calculate_spot_price, validate_pool


@pytest.mark.function("validate_pool")
def test_valid_pool(initial_pool: PoolState) -> None:
    assert validate_pool(initial_pool) is None
    assert initial_pool == PoolState(10, 20_000)


@pytest.mark.function("validate_pool")
@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_invalid_reserves(bad: float) -> None:
    for state in (PoolState(bad, 20_000), PoolState(10, bad)):
        with pytest.raises(ValueError):
            validate_pool(state)


@pytest.mark.function("calculate_invariant")
def test_invariant(initial_pool: PoolState) -> None:
    assert calculate_invariant(initial_pool) == pytest.approx(200_000, rel=1e-12)


@pytest.mark.function("calculate_spot_price")
@pytest.mark.parametrize("state,spot", [(PoolState(10, 20_000), 2000), (PoolState(5, 15_000), 3000)])
def test_spot(state: PoolState, spot: float) -> None:
    assert calculate_spot_price(state) == pytest.approx(spot, rel=1e-12)


@pytest.mark.function("calculate_pool_value")
def test_pool_value(initial_pool: PoolState) -> None:
    assert calculate_pool_value(initial_pool, 2500) == pytest.approx(45_000, rel=1e-12)


@pytest.mark.function("calculate_pool_value")
@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_bad_external_price(initial_pool: PoolState, price: float) -> None:
    with pytest.raises(ValueError):
        calculate_pool_value(initial_pool, price)
