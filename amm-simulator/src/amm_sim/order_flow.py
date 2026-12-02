"""Learner contracts for order flow."""

from __future__ import annotations

import numpy

from .config import CustomerFlowConfig
from .models import CustomerOrder, CustomerScheduleBank


# Generate reusable exogenous customer orders.
def generate_customer_schedule_bank(
    config: CustomerFlowConfig,
    n_paths: int,
    n_steps: int,
    dt_days: float,
    rng: numpy.random.Generator,
) -> CustomerScheduleBank:
    """
    PURPOSE:
        Generate reusable exogenous customer orders.

    THEORY:
        Each interval has Poisson(rate*dt_days) arrivals. Input notionals are uniform
        and independent buy choices have the configured probability.

    PARAMETERS:
        config (CustomerFlowConfig). Model configuration with units defined in
        config.py.
        n_paths (int). Integer number of independent schedules.
        n_steps (int). Integer number of transitions per path.
        dt_days (float). Length of a transition in calendar days.
        rng (numpy.random.Generator). Explicit NumPy random generator.

    RETURNS:
        CustomerScheduleBank. One schedule per path and one order list per transition,
        with notionals in USDC.

    EXAMPLE:
        With rate 0, two paths and two transitions yield [[[],[]],[[],[]]].

    ASSUMPTIONS:
        Customer choices are exogenous and independent of fee rates and external price
        shocks.

    EDGE CASES:
        Use the supplied generator. Zero steps give empty schedules. Keep SELL_ETH
        notionals in USDC until execution.

    IMPLEMENTATION GUIDANCE:
        Model arrival count, side and size separately.

    CHECKPOINT:
        08
    """
    rate = config.arrival_rate_per_day
    low = config.min_notional_usdc
    high = config.max_notional_usdc
    buy_probability = config.buy_probability
    if not numpy.isfinite([rate, dt_days, low, high, buy_probability]).all():
        raise ValueError("Customer flow parameters must be finite.")
    if rate < 0 or dt_days < 0:
        raise ValueError("Arrival rate and interval length must be nonnegative.")
    if not 0 < low <= high or not 0 <= buy_probability <= 1:
        raise ValueError("Expected positive ordered notional bounds and a probability in [0, 1].")

    counts = rng.poisson(rate * dt_days, size=(n_paths, n_steps))
    bank = []
    for path_counts in counts:
        schedule = []
        for count in path_counts:
            buys = rng.random(count) < buy_probability
            notionals = rng.uniform(low, high, count)
            schedule.append([
                CustomerOrder("BUY_ETH" if buy else "SELL_ETH", float(notional))
                for buy, notional in zip(buys, notionals, strict=True)
            ])
        bank.append(schedule)
    return bank
