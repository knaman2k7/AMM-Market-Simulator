# AMM Simulator implementation timeline

Complete the 43 learner functions in the order below. Run each checkpoint’s
tests from the project root before moving on. Check off functions as you finish
them. Demo and experiment commands are in the [README](README.md).

## Checkpoint 01 · Validate and value reserves

- [ ] **01.** `validate_pool` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **02.** `calculate_invariant` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **03.** `calculate_spot_price` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **04.** `calculate_pool_value` · [`lp.py`](src/amm_sim/lp.py)

```
python -m pytest -q tests/test_checkpoint_01.py
```

## Checkpoint 02 · Quote and execute exact-input swaps

- [ ] **05.** `quote_exact_input` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **06.** `calculate_average_execution_price` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **07.** `calculate_curve_price_impact` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **08.** `execute_exact_input_swap` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **09.** `calculate_input_notional_usdc` · [`pool.py`](src/amm_sim/pool.py)
- [ ] **10.** `calculate_fee_value_usdc` · [`pool.py`](src/amm_sim/pool.py)

```sh
python -m pytest -q tests/test_checkpoint_02.py
```

## Checkpoint 03 · Find and execute optimal arbitrage

- [ ] **11.** `determine_arbitrage_direction` · [`arbitrage.py`](src/amm_sim/arbitrage.py)
- [ ] **12.** `calculate_arbitrage_profit` · [`arbitrage.py`](src/amm_sim/arbitrage.py)
- [ ] **13.** `calculate_optimal_arbitrage_input` · [`arbitrage.py`](src/amm_sim/arbitrage.py)
- [ ] **14.** `execute_optimal_arbitrage` · [`arbitrage.py`](src/amm_sim/arbitrage.py)

```sh
python -m pytest -q tests/test_checkpoint_03.py
```

## Checkpoint 04 · Model LP shares, benchmark returns and attribute P&L

- [ ] **15.** `calculate_lp_share_fraction` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **16.** `calculate_initial_lp_supply` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **17.** `deposit_proportional_liquidity` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **18.** `withdraw_lp_tokens` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **19.** `calculate_lp_position_value` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **20.** `calculate_hold_value` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **21.** `calculate_simple_return` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **22.** `calculate_excess_return` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **23.** `calculate_relative_to_hold` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **24.** `calculate_analytical_impermanent_loss` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **25.** `calculate_analytical_aligned_reserves` · [`lp.py`](src/amm_sim/lp.py)
- [ ] **26.** `calculate_pnl_breakdown` · [`lp.py`](src/amm_sim/lp.py)

```sh
python -m pytest -q tests/test_checkpoint_04.py
```

## Checkpoint 05 · Generate exact GBM price paths

- [ ] **27.** `calculate_gbm_step` · [`prices.py`](src/amm_sim/prices.py)
- [ ] **28.** `generate_gbm_path` · [`prices.py`](src/amm_sim/prices.py)

```sh
python -m pytest -q tests/test_checkpoint_05.py
```

## Checkpoint 06 · Simulate an externally supplied price path

- [ ] **29.** `create_trade_record` · [`simulation.py`](src/amm_sim/simulation.py)
- [ ] **30.** `update_cumulative_totals` · [`simulation.py`](src/amm_sim/simulation.py)
- [ ] **31.** `create_snapshot` · [`simulation.py`](src/amm_sim/simulation.py)
- [ ] **32.** `simulate_path` (arbitrage-only path) · [`simulation.py`](src/amm_sim/simulation.py)

```sh
python -m pytest -q tests/test_checkpoint_06.py
```

## Checkpoint 07 · Estimate and compare Monte Carlo outcomes

- [ ] **33.** `summarize_distribution` · [`statistics.py`](src/amm_sim/statistics.py)
- [ ] **34.** `extract_path_metrics` · [`statistics.py`](src/amm_sim/statistics.py)
- [ ] **35.** `summarize_scenario` · [`statistics.py`](src/amm_sim/statistics.py)
- [ ] **36.** `compare_paired_scenarios` · [`statistics.py`](src/amm_sim/statistics.py)
- [ ] **37.** `calculate_fee_policy_flip_rate` · [`statistics.py`](src/amm_sim/statistics.py)
- [ ] **38.** `run_monte_carlo` · [`monte_carlo.py`](src/amm_sim/monte_carlo.py)
- [ ] **39.** `run_fee_volatility_grid` · [`experiments.py`](src/amm_sim/experiments.py)

```sh
python -m pytest -q tests/test_checkpoint_07.py
```

## Checkpoint 08 · Generate customer schedules and process orders

- [ ] **40.** `generate_customer_schedule_bank` · [`order_flow.py`](src/amm_sim/order_flow.py)

Then extend [`simulate_path`](src/amm_sim/simulation.py) from Checkpoint 06 to process supplied
customer orders and run an arbitrage check after each order.

```sh
python -m pytest -q tests/test_checkpoint_08.py
```

## Checkpoint 09 · Check path-count convergence and observation frequency

- [ ] **41.** `aggregate_normal_shocks` · [`experiments.py`](src/amm_sim/experiments.py)
- [ ] **42.** `run_convergence_study` · [`experiments.py`](src/amm_sim/experiments.py)
- [ ] **43.** `run_timestep_sensitivity` · [`experiments.py`](src/amm_sim/experiments.py)

```sh
python -m pytest -q tests/test_checkpoint_09.py
```
