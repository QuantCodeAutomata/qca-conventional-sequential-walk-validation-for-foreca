# AGENTS.md — Persistent Memory for This Repository

## Project Summary
CCAR/CECL forecast-gap attribution: 8 experiments comparing Sequential Walk,
Exact Shapley, Owen Value, Integrated Gradients, Gradient SHAP, Permutation SHAP,
Kernel SHAP, and Cross-Method Benchmark using a synthetic quadratic forecast engine.

## Repo Structure
- `src/` — core attribution logic (forecast_engine, sequential_walk, exact_shapley, owen_value, integrated_gradients, gradient_shap, permutation_shap, kernel_shap, diagnostics, synthetic_data)
- `exp/` — experiment runner scripts (exp_1 through exp_8)
- `tests/` — 161 pytest tests
- `results/` — output CSVs, PNGs, and RESULTS.md

## Key Constants (synthetic run pair)
- F(x⁰) = 2.095306
- F(x¹) = 1.957222
- Δ = −0.138084
- Players: launch_point, macro, model_suite, biz_assumptions, overlays
- Features per player: 3, 4, 3, 2, 2 (14 total)

## Implementation Notes
- `ForecastEngine` in `src/forecast_engine.py`: quadratic polynomial with cross-terms
- `SyntheticRunPair` in `src/synthetic_data.py`: generates run-0 and run-1 input dicts with fixed seed
- Coalition cache keyed by frozenset of player names; bitmask also supported
- `SequentialWalkRunner.contributions_dataframe()` returns df indexed by permutation string, columns = player names only
- Owen Value uses two-level hierarchy: {credit_inputs: [launch_point, macro, model_suite], management_inputs: [biz_assumptions, overlays]}
- IG and GradSHAP operate at feature granularity (14 features), not block level — results don't aggregate directly to 5-player tables

## Test Suite
- 161 total tests, all passing
- Run with: `pytest tests/ -v`
- Key test files: test_sequential_walk.py (24 tests), test_exact_shapley.py, test_owen_value.py, test_integrated_gradients.py, test_gradient_shap.py, test_permutation_shap.py, test_kernel_shap.py, test_forecast_engine.py

## Known Design Decisions
- No real Massive API data is used; all data is synthetic
- Exp 8 cross-method table shows 0.0 for IG/GradSHAP at player level (correct: they operate at feature level)
- All experiments use the same fixed random seed for reproducibility
- Gradient methods require `forecast_engine.py` to expose `gradient()` method in addition to `evaluate()`
