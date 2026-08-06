# Forecast-Gap Attribution — CCAR/CECL Sequential Walk & Shapley Methods

A reproducible Python implementation of eight forecast-gap attribution experiments
for CCAR/CECL-style credit forecasting systems.  The framework supports:

- **Sequential Walk** (conventional, order-dependent)
- **Exact Shapley** (order-independent, efficient)
- **Owen Value / Hierarchical Shapley** (group-aware, exact reconciliation)
- **Integrated Gradients** (continuous/differentiable inputs only)
- **Gradient SHAP** (Monte Carlo gradient attribution, baseline-sensitive)
- **Permutation SHAP** (Monte Carlo approximation to Shapley)
- **Kernel SHAP** (weighted-regression approximation to Shapley)
- **Cross-Method Benchmark** (unified comparison + admissibility map)

## Repository Structure

```
.
├── data/                 # Placeholder — synthetic data is generated in-memory
├── src/                  # Core attribution implementations
│   ├── forecast_engine.py
│   ├── synthetic_data.py
│   ├── sequential_walk.py
│   ├── exact_shapley.py
│   ├── owen_value.py
│   ├── integrated_gradients.py
│   ├── gradient_shap.py
│   ├── permutation_shap.py
│   ├── kernel_shap.py
│   └── diagnostics.py
├── exp/                  # Experiment runners
│   ├── exp_1_sequential_walk.py
│   ├── exp_2_exact_shapley.py
│   ├── exp_3_owen_value.py
│   ├── exp_4_integrated_gradients.py
│   ├── exp_5_gradient_shap.py
│   ├── exp_6_permutation_shap.py
│   ├── exp_7_kernel_shap.py
│   └── exp_8_benchmarking.py
├── tests/                # pytest test suite (161 tests)
├── results/              # Output CSVs, PNGs, and RESULTS.md
└── README.md
```

## Setup

```bash
pip install numpy pandas scipy matplotlib seaborn
```

All other dependencies (itertools, math, dataclasses, functools) are from the
Python standard library.

## Running Experiments

```bash
# Individual experiment
python exp/exp_1_sequential_walk.py

# All experiments
for i in 1 2 3 4 5 6 7 8; do python exp/exp_${i}_*.py; done

# Test suite
pytest tests/ -v
```

## Synthetic Forecast Engine

Because real CCAR/CECL forecast systems are proprietary, experiments use a
synthetic **nonlinear quadratic forecast engine** defined over five player blocks:

| Block | Features |
|---|---|
| `launch_point` | balance_avg, wtd_avg_rating, collateral_ratio |
| `macro` | uer_peak, gdp_trough, hpi_change, rate_shock |
| `model_suite` | pd_intercept, lgd_severity, ead_utilization |
| `biz_assumptions` | origination_growth, repayment_rate |
| `overlays` | expert_adj_pd, expert_adj_lgd |

The engine is designed to be:
- **Nonlinear** — quadratic cross-feature interactions ensure order-dependence of
  the sequential walk.
- **Differentiable** — enabling Integrated Gradients and Gradient SHAP.
- **Exact** — all Shapley identities verify to machine precision.

## Key Findings

See [results/RESULTS.md](results/RESULTS.md) for full metrics and plots.

- Δ = F(x¹) − F(x⁰) = **−0.138084**
- Every Shapley-family method reconciles to Δ exactly and is order-independent.
- Sequential walk reconciles for any fixed order but differs across orders.
- IG achieves machine-precision completeness on the continuous quadratic engine.
- Gradient SHAP reconciles to a baseline-dependent target — semantically different
  from Δ unless the baseline is degenerate at x⁰.
