# AMM Simulator: Liquidity Provision, Arbitrage and Market Volatility

Under what combinations of market volatility, trading fees and order flow does
providing liquidity to a constant-product AMM outperform holding the same assets?

An automated market maker quotes and executes trades from pooled reserves. When
the external ETH price moves, arbitrageurs trade against stale pool quotes while
a profitable opportunity exists. These trades change the pool's holdings.
Comparing liquidity provision with holding the original ETH and USDC isolates
the effect of participating in the pool from the effect of owning ETH.

## Model and accounting

- The initial pool holds 10 ETH and 20,000 USDC at an external price of
  2,000 USDC/ETH. Its initial marked value is 40,000 USDC.
- Actual reserves are `x` ETH and `y` USDC. The reserve product is `k = x*y`,
  and the marginal pool price before fees is `y/x` in USDC/ETH. The
  external market price `P` uses the same units.
- Exact-input swaps apply the fee to the input. The full input enters the
  actual reserves, while the input net of fees determines the quote. The
  product stays constant at zero fees and grows on valid positive trades
  with retained fees. Nominal fee statistics report execution-time marks.
- Optimal arbitrage trades towards a fee-dependent no-trade band. Each
  interval begins with a new external observation and an arbitrage check.
  With customer flow enabled, each sequential customer swap is followed by a
  fresh arbitrage check at that same observation price.
- Mark LP wealth as `x*P + y`. Value holding at the same price using the
  original ETH and USDC balances. Excess return is the difference in wealth
  divided by initial capital. Relative-to-hold performance uses current
  holding wealth as its denominator. Reserve balances already include retained fees.
- Fee-free, perfectly arbitraged results can be checked against analytical
  impermanent loss and terminal reserve benchmarks. Proportional deposits and
  withdrawals are independent exercises in LP share accounting.

The model uses GBM with annualized drift 0.05 and baseline volatility 0.50.
A baseline run observes 30 steps over 30 calendar days on a 365-day basis.
The default grid uses volatilities 20%, 50% and 80%, and fees 0%, 0.05%,
0.10%, 0.30% and 1.00%, with 1,000 paths per cell and seed 42. Shared
shocks align comparisons across scenarios.

The research runs model one LP with full ownership and fixed capital,
fixed USDC value, discrete market observations, and an external market with
infinite depth, zero spreads, arbitrage fees and latency. Gas and capital
constraints are absent. The baseline uses arbitrage only. The optional customer
model uses Poisson arrivals, equally likely buy/sell orders and uniform
20–200 USDC notionals by default. Customer participation is fee-independent.
The model excludes protocol fee distribution and concentrated liquidity.
These settings define a simulation experiment, and the customer assumptions
are stylized.

## Installation

From the `amm-simulator` directory, using Python 3.11 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Checkpoints

Read the corresponding function contracts and implement one checkpoint at a
time. Run its tests, investigate failures using units, invariants and independent
benchmarks, and move on when those tests pass. Start with `validate_pool` in
`src/amm_sim/pool.py`.

The pytest report groups numbered cases by function and puts integration cases
under **Across function tests**. Failed cases show the test state, the expected
result and what actually happened. Starter stubs appear as **Not Completed Yet**,
and cases that reach a prerequisite stub appear as **BLOCKED**. Both keep the
checkpoint exit status nonzero. Add `--tb=short` for pytest tracebacks.

### 01 · Validate and value reserves

Prerequisites — None.  
Demo or check — Pool value assertions.

Functions — `validate_pool`, `calculate_invariant`, `calculate_spot_price`, `calculate_pool_value`.

```sh
python -m pytest -q tests/test_checkpoint_01.py
```

### 02 · Quote and execute exact-input swaps

Prerequisites — 01.  
Demo or check — demo swap-curve.

Functions — `quote_exact_input`, `calculate_average_execution_price`, `calculate_curve_price_impact`, `execute_exact_input_swap`, `calculate_input_notional_usdc`, `calculate_fee_value_usdc`.

```sh
python -m pytest -q tests/test_checkpoint_02.py
```

### 03 · Find and execute optimal arbitrage

Prerequisites — 01–02.  
Demo or check — demo arbitrage.

Functions — `determine_arbitrage_direction`, `calculate_arbitrage_profit`, `calculate_optimal_arbitrage_input`, `execute_optimal_arbitrage`.

```sh
python -m pytest -q tests/test_checkpoint_03.py
```

### 04 · Model LP shares, benchmark returns and attribute P&L

Prerequisites — 01–03.  
Demo or check — demo il.

Functions — `calculate_lp_share_fraction`, `calculate_initial_lp_supply`, `deposit_proportional_liquidity`, `withdraw_lp_tokens`, `calculate_lp_position_value`, `calculate_hold_value`, `calculate_simple_return`, `calculate_excess_return`, `calculate_relative_to_hold`, `calculate_analytical_impermanent_loss`, `calculate_analytical_aligned_reserves`, `calculate_pnl_breakdown`.

```sh
python -m pytest -q tests/test_checkpoint_04.py
```

### 05 · Generate exact GBM price paths

Prerequisites — None for GBM; complete 01–04 first in the curriculum.  
Demo or check — demo gbm.

Functions — `calculate_gbm_step`, `generate_gbm_path`.

```sh
python -m pytest -q tests/test_checkpoint_05.py
```

### 06 · Simulate an externally supplied price path

Prerequisites — 01–04; demo also uses 05.  
Demo or check — demo wealth.

Functions — `create_trade_record`, `update_cumulative_totals`, `create_snapshot`, `simulate_path`.

```sh
python -m pytest -q tests/test_checkpoint_06.py
```

### 07 · Estimate and compare Monte Carlo outcomes

Prerequisites — 01–06.  
Demo or check — experiment grid.

Functions — `summarize_distribution`, `extract_path_metrics`, `summarize_scenario`, `compare_paired_scenarios`, `calculate_fee_policy_flip_rate`, `run_monte_carlo`, `run_fee_volatility_grid`.

```sh
python -m pytest -q tests/test_checkpoint_07.py
```

### 08 · Generate customer schedules and process orders

Prerequisites — 01–07.  
Demo or check — experiment customers.

Functions — `generate_customer_schedule_bank`.

```sh
python -m pytest -q tests/test_checkpoint_08.py
```

### 09 · Check path-count convergence and observation frequency

Prerequisites — 01–07.  
Demo or check — experiment convergence, experiment timestep.

Functions — `aggregate_normal_shocks`, `run_convergence_study`, `run_timestep_sensitivity`.

```sh
python -m pytest -q tests/test_checkpoint_09.py
```

Run all checkpoints together with `python -m pytest -q`.

## Command line

```sh
python -m amm_sim demo swap-curve
python -m amm_sim demo arbitrage
python -m amm_sim demo il
python -m amm_sim demo gbm
python -m amm_sim demo wealth
python -m amm_sim experiment grid
python -m amm_sim experiment customers
python -m amm_sim experiment convergence
python -m amm_sim experiment timestep
```

Use `--help` on a subcommand to see options. The GBM demo defaults to three
paths for legibility. Use `--n-paths` to change the sample size. Convergence
accepts `--path-counts` for explicit sample prefixes, and time-step sensitivity
accepts `--step-counts` whose values must divide the finest grid.

## Research outputs

Commands save PNGs under `results/figures/`. Experiments also save CSVs under
`results/tables/` and JSON provenance under `results/manifests/`, including
configuration, seed, software versions and model assumptions. Pass
`--output-dir` to use another root. CSV returns are fractions. Charts use
percentages or percentage points where indicated. Complete the corresponding
learner functions before running commands to generate research outputs.
