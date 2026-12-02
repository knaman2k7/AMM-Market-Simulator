"""Learner contracts for prices."""

from __future__ import annotations

import numpy as np

from .pool import validatePosValue, validateNNValue


# Take one exact GBM price step.
def calculate_gbm_step(
    previous_price: float,
    mu: float,
    sigma: float,
    dt_years: float,
    z: float,
) -> float:
    """
    PURPOSE:
        Take one exact GBM price step.

    THEORY:
        P_next = P*exp((mu-sigma²/2)*dt + sigma*sqrt(dt)*z).

    PARAMETERS:
        previous_price (float). Current ETH price in USDC/ETH.
        mu (float). Annualized fractional drift.
        sigma (float). Annualized volatility in inverse square-root years.
        dt_years (float). Elapsed years on a 365-day basis.
        z (float). One dimensionless standard-normal shock.

    RETURNS:
        float. Positive finite price in USDC/ETH.

    EXAMPLE:
        P=2000, mu=0.05, sigma=0.60, dt=1/365, z=1 gives 2063.072654864.

    ASSUMPTIONS:
        The model uses constant annualized drift and volatility on a 365-day year.

    EDGE CASES:
        Validate positive finite price and dt, nonnegative finite sigma and finite mu
        and shock. Reject nonfinite or nonpositive outcomes.

    IMPLEMENTATION GUIDANCE:
        The supplied shock already represents one standard-normal draw.

    CHECKPOINT:
        05
    """

    validatePosValue(previous_price)
    validatePosValue(dt_years)
    validateNNValue(sigma)
    if not np.isfinite(mu):
        raise ValueError
    
    return previous_price * np.exp( dt_years*(mu-0.5*sigma**2) + z*sigma*np.sqrt(dt_years) )

# Construct a complete price path with explicit shocks.
def generate_gbm_path(
    initial_price: float,
    mu: float,
    sigma: float,
    dt_years: float,
    z_shocks: np.ndarray,
) -> np.ndarray:
    """
    PURPOSE:
        Construct a complete price path with explicit shocks.

    THEORY:
        Consecutive observations use the exact GBM transition at the same dt.

    PARAMETERS:
        initial_price (float). Starting ETH price in USDC/ETH.
        mu (float). Annualized fractional drift.
        sigma (float). Annualized volatility in inverse square-root years.
        dt_years (float). Elapsed years on a 365-day basis.
        z_shocks (numpy.ndarray). 1D array of dimensionless standard-normal shocks.

    RETURNS:
        numpy.ndarray. One-dimensional float64 price array in USDC/ETH, with N+1 values.

    EXAMPLE:
        Initial 2000, mu=sigma=0 and shocks [1,-1] give [2000,2000,2000].

    ASSUMPTIONS:
        The model uses constant annualized drift and volatility on a 365-day year.

    EDGE CASES:
        Require a 1D finite shock array and valid model inputs. Empty shocks retain only
        the initial price. Use no RNG.

    IMPLEMENTATION GUIDANCE:
        Observation zero precedes every shock.

    CHECKPOINT:
        05
    """

    validatePosValue(initial_price)
    validatePosValue(dt_years)
    validateNNValue(sigma)
    if not np.isfinite(mu):
            raise ValueError

    ret = [initial_price]

    for z in z_shocks:
        ret.append(
            calculate_gbm_step(
                ret[-1],
                mu, sigma,dt_years,z
            )
        )

    return np.array(ret)

