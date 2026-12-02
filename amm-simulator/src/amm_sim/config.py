"""Frozen configuration with prices in USDC/ETH and calendar time in days."""

from dataclasses import dataclass

from .models import PoolState

DAYS_PER_YEAR = 365
DEFAULT_POOL = PoolState(10.0, 20_000.0)
DEFAULT_PRICE = 2_000.0
DEFAULT_MU = 0.05
DEFAULT_SIGMA = 0.50
DEFAULT_FEE = 0.003
DEFAULT_HORIZON_DAYS = 30.0
DEFAULT_STEPS = 30
DEFAULT_PATHS = 1_000
DEFAULT_DEMO_PATHS = 3
DEFAULT_SEED = 42
VOLATILITY_LEVELS = (0.20, 0.50, 0.80)
FEE_LEVELS = (0.0, 0.0005, 0.001, 0.003, 0.01)
CONVERGENCE_COUNTS = (100, 500, 1_000, 5_000, 10_000)
TIMESTEP_COUNTS = (30, 120, 720)


@dataclass(frozen=True)
class ScenarioConfig:
    """Settings for one volatility and fee, expressed as fractions."""

    initial_pool: PoolState = DEFAULT_POOL
    initial_price_usdc_per_eth: float = DEFAULT_PRICE
    mu: float = DEFAULT_MU
    sigma: float = DEFAULT_SIGMA
    fee_rate: float = DEFAULT_FEE
    horizon_days: float = DEFAULT_HORIZON_DAYS
    n_steps: int = DEFAULT_STEPS
    n_paths: int = DEFAULT_PATHS
    seed: int = DEFAULT_SEED
    customer_flow_enabled: bool = False

    @property
    def dt_years(self) -> float:
        """Calendar years per observation interval."""
        return self.horizon_days / (DAYS_PER_YEAR * self.n_steps)


@dataclass(frozen=True)
class CustomerFlowConfig:
    """Exogenous daily arrival rate, USDC notional bounds and buy probability."""

    arrival_rate_per_day: float = 10.0
    min_notional_usdc: float = 20.0
    max_notional_usdc: float = 200.0
    buy_probability: float = 0.5


@dataclass(frozen=True)
class ExperimentConfig:
    """Shared settings and scenario axes for a fee-volatility grid."""

    initial_pool: PoolState = DEFAULT_POOL
    initial_price_usdc_per_eth: float = DEFAULT_PRICE
    mu: float = DEFAULT_MU
    horizon_days: float = DEFAULT_HORIZON_DAYS
    n_steps: int = DEFAULT_STEPS
    n_paths: int = DEFAULT_PATHS
    seed: int = DEFAULT_SEED
    volatility_levels: tuple[float, ...] = VOLATILITY_LEVELS
    fee_levels: tuple[float, ...] = FEE_LEVELS
    customer_flow_enabled: bool = False
