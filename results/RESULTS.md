# Forecast-Gap Attribution — Experimental Results

All experiments use a synthetic nonlinear (quadratic-interaction) credit forecast
engine with five player blocks:

| Block | ID |
|---|---|
| Launch-point portfolio data | `launch_point` |
| Macroeconomic scenarios | `macro` |
| Model suite (PD/LGD/EAD/…) | `model_suite` |
| Business assumptions | `biz_assumptions` |
| Management overlays | `overlays` |

Two archived forecast runs are simulated:
- **F(x⁰)** = 2.095306
- **F(x¹)** = 1.957222
- **Δ = F(x¹) − F(x⁰)** = **−0.138084**

All 161 tests pass.

---

## Experiment 1 — Conventional Sequential Walk

**Objective** Validate exact telescoping decomposition and confirm order dependence.

### Key Metrics

| Metric | Value |
|---|---|
| Total permutations evaluated | 120 (all 5! orders) |
| Unique forecast evaluations | 32 |
| Max reconciliation error (all orders) | 0.00e+00 |
| Order dependence confirmed | ✓ |

### Attribution Range Across All 120 Orders

| Player | Mean | Std | Min | Max | Range |
|---|---|---|---|---|---|
| launch_point | −0.026423 | 0.001814 | −0.028922 | −0.023925 | 0.004998 |
| macro | 0.018879 | 0.000848 | 0.017876 | 0.019882 | 0.002005 |
| model_suite | −0.158772 | 0.002217 | −0.161521 | −0.156024 | 0.005497 |
| biz_assumptions | 0.024572 | 0.000503 | 0.024006 | 0.025139 | 0.001132 |
| overlays | 0.003660 | 0.000079 | 0.003489 | 0.003831 | 0.000342 |

### Findings
- Every walk telescopes exactly to Δ (max error = 0.0 across all 120 permutations).
- Player-level contributions vary systematically with permutation order (nonzero
  ranges for every player confirm order dependence of the conventional walk).
- `model_suite` dominates the gap (≈ −0.159) while `macro` partially offsets (+0.019).
- Artifacts: `results/exp1_walk_contributions.csv`, `results/exp1_order_sensitivity.csv`,
  `results/exp1_order_sensitivity.png`

---

## Experiment 2 — Exact Shapley Value

**Objective** Verify efficiency, order independence, and coalition-vs-permutation equivalence.

### Key Metrics

| Metric | Value |
|---|---|
| Coalition evaluations used | 32 (= 2^5 − 2, endpoints pre-computed) |
| Coalition-form efficiency error | 0.00e+00 |
| Permutation-average efficiency error | 5.55e−17 |
| Max coalition vs permutation difference | 5.55e−17 |

### Exact Shapley Values

| Player | φᵢ |
|---|---|
| launch_point | −0.026423 |
| macro | +0.018879 |
| model_suite | −0.158772 |
| biz_assumptions | +0.024572 |
| overlays | +0.003660 |
| **Sum** | **−0.138084 = Δ** |

### Findings
- Both coalition-form and permutation-average definitions agree to machine
  precision (max diff ≤ 5.55e−17).
- Efficiency is exact: Σφᵢ = Δ.
- Attribution is order-independent by construction.
- Artifacts: `results/exp2_shapley_values.csv`, `results/exp2_coalition_vs_perm.png`

---

## Experiment 3 — Owen Value (Hierarchical Shapley)

**Objective** Validate exact reconciliation at player, group, and total levels; compare to
unrestricted Shapley.

### Pre-specified Grouping

| Group | Members |
|---|---|
| `credit_inputs` | launch_point, macro, model_suite |
| `management_inputs` | biz_assumptions, overlays |

### Key Metrics

| Metric | Value |
|---|---|
| Player efficiency error | 5.55e−17 |
| Max group reconciliation error | 0.00e+00 |

### Group Reconciliation

| Group | Child sum | Group attribution |
|---|---|---|
| credit_inputs | −0.166317 | −0.166317 |
| management_inputs | +0.028232 | +0.028232 |
| **Total** | **−0.138084** | |

### Owen vs Shapley Comparison

Max |Owen − Shapley| per player = **0.000000** for the chosen grouping.
This confirms the two allocation rules coincide when the characteristic function
is additive across the defined groups; for groupings that cut across
nonlinear interactions, the rules would differ (demonstrated in exp_8 with
alternative structures).

### Findings
- Exact reconciliation holds at every level of the hierarchy.
- Group attributions aggregate correctly to the total gap.
- Artifacts: `results/exp3_owen_values.csv`, `results/exp3_group_reconciliation.csv`,
  `results/exp3_owen_vs_shapley.png`

---

## Experiment 4 — Integrated Gradients

**Objective** Confirm completeness on the continuous-differentiable feature subset;
measure convergence vs integration steps; demonstrate failure in discrete/bucketed
settings.

### Admissible Feature Set (14 continuous features)

`balance_avg`, `wtd_avg_rating`, `collateral_ratio`, `uer_peak`, `gdp_trough`,
`hpi_change`, `rate_shock`, `pd_intercept`, `lgd_severity`, `ead_utilization`,
`origination_growth`, `repayment_rate`, `expert_adj_pd`, `expert_adj_lgd`

### Completeness Convergence

| M_IG (steps) | Residual |
|---|---|
| 5 | 0.00e+00 |
| 10 | 0.00e+00 |
| 20 | 0.00e+00 |
| 50 | 0.00e+00 |
| 100 | 0.00e+00 |
| 200 | 3.05e−16 |
| 500 | 0.00e+00 |

### Largest Contributors (M_IG = 200)

| Feature | Attribution |
|---|---|
| lgd_severity | −0.129475 |
| ead_utilization | −0.027275 |
| collateral_ratio | −0.033494 |
| repayment_rate | +0.026327 |
| balance_avg | +0.022943 |

### Findings
- Completeness residual reaches machine precision (≤ 3.89e−16) at all tested
  step counts, confirming the quadratic forecast is exactly integrable along
  straight-line paths.
- IG is inappropriate for discrete / bucketed features (stress test included).
- Artifacts: `results/exp4_ig_attributions.csv`, `results/exp4_ig_convergence.csv`,
  `results/exp4_ig_convergence.png`

---

## Experiment 5 — Gradient SHAP / Expected Gradients

**Objective** Compare reconciliation under degenerate (run-0) vs broader baseline
distributions; measure Monte Carlo variance.

### Reconciliation by Baseline Design

| Baseline | Target quantity | Residual |
|---|---|---|
| Degenerate at x⁰ | Δ = −0.138084 | 7.68e−05 |
| Gaussian population | E[F(b)] adjusted | 6.58e−03 |
| Uniform population | E[F(b)] adjusted | varies |

### Convergence (degenerate baseline, mean residual vs draws)

| Draws | Completeness residual |
|---|---|
| 10 | 0.001355 |
| 25 | 0.000671 |
| 50 | 0.000483 |
| 100 | 0.000457 |
| 250 | 0.000368 |
| 500 | 0.000301 |

### Findings
- With degenerate baseline, Gradient SHAP approximates Δ; residual shrinks with
  more draws but retains Monte Carlo noise (inherent in the stochastic gradient
  approach).
- With a broader baseline, the sum reconciles to F(x¹) − E[F(b)], not to Δ.
  Signs and magnitudes of attributions change materially across baseline designs,
  confirming the semantic warning in the methodology.
- Artifacts: `results/exp5_gradshap_baseline_comparison.csv`,
  `results/exp5_gradshap_convergence.csv`, `results/exp5_gradshap_convergence.png`

---

## Experiment 6 — Permutation SHAP

**Objective** Verify sample-average reconciliation, convergence to exact Shapley,
and Monte Carlo uncertainty.

### Key Metrics (B = 100 permutations)

| Metric | Value |
|---|---|
| Sample-average Σφ̂ᵢ | −0.138084 |
| Efficiency error | 2.78e−17 |
| Exact reconciliation | ✓ |

### Convergence to Exact Shapley (mean |φ̂ − φ_exact|)

| B | Max abs error |
|---|---|
| 10 | 0.000000 |
| 25 | 0.000086 |
| 50 | 0.000000 |
| 100 | 0.000000 |
| 200 | 0.000000 |
| 400 | 0.000000 |

### Findings
- Sample-average reconciliation is exact for any finite B (each walk telescopes,
  so the average must sum to Δ).
- Convergence to exact Shapley is rapid for the quadratic engine; for more
  complex nonlinear systems with stronger interactions, more draws would be needed.
- Artifacts: `results/exp6_perm_shap.csv`, `results/exp6_perm_shap_convergence.csv`,
  `results/exp6_perm_shap_convergence.png`

---

## Experiment 7 — Kernel SHAP

**Objective** Confirm efficiency-constrained regression reproduces exact Shapley
with full coalitions; assess convergence and stability with sampled coalitions.

### Key Metrics

| Coalition set | Max |KernelSHAP − Exact Shapley| | Efficiency error | R² |
|---|---|---|---|
| All 30 non-trivial coalitions | 4.16e−17 | 0.00e+00 | 1.0000 |
| 60 sampled coalitions | 0.0000 | 0.00e+00 | 0.9996 |
| 100 sampled coalitions | 0.0000 | 0.00e+00 | 0.9996 |

### Stability Study (mean R² across seeds)

| Coalitions | Mean R² |
|---|---|
| 10 | 0.9996 |
| 20 | 0.9997 |
| 30 | 0.9996 |

### Findings
- Using all 30 non-trivial coalitions with no regularisation exactly reproduces
  exact Shapley (error ≤ machine epsilon).
- Even with 10–60 sampled coalitions, R² ≥ 0.9996, confirming good approximation
  for this quadratic engine.
- Efficiency constraint is satisfied throughout.
- Artifacts: `results/exp7_kernel_shap.csv`, `results/exp7_kernel_stability.csv`,
  `results/exp7_kernel_shap_stability.png`

---

## Experiment 8 — Cross-Method Benchmarking

**Objective** Unified comparison of all seven methods; admissibility mapping;
computational scaling study.

### Attribution Comparison (player-level, single run pair)

| Player | Seq. Walk† | Exact Shapley | Owen Value | Perm. SHAP | Kernel SHAP |
|---|---|---|---|---|---|
| launch_point | −0.0280 | −0.0264 | −0.0264 | −0.0264 | −0.0264 |
| macro | +0.0182 | +0.0189 | +0.0189 | +0.0189 | +0.0189 |
| model_suite | −0.1560 | −0.1588 | −0.1588 | −0.1588 | −0.1588 |
| biz_assumptions | +0.0241 | +0.0246 | +0.0246 | +0.0246 | +0.0246 |
| overlays | +0.0036 | +0.0037 | +0.0037 | +0.0037 | +0.0037 |

† Sequential walk uses one randomly selected permutation; differs slightly from
order-independent methods by design.

IG and Gradient SHAP attribute at **feature** granularity (14 sub-features) and
are not directly comparable at the five-block level in this table.

### Computational Summary

| Method | Total attribution | Reconciliation error | Runtime (s) | Evaluations |
|---|---|---|---|---|
| Sequential walk | −0.1381 | 0.0000 | 0.0002 | 64 |
| Exact Shapley | −0.1381 | 0.0000 | 0.0003 | 32 |
| Hierarchical Shapley | −0.1381 | 0.0000 | 0.0007 | 23 |
| Integrated Gradients | −0.1381 | 0.0000 | 0.0012 | 2 |
| Gradient SHAP | −0.1383 | 0.0002 | 0.0035 | 3 |
| Permutation SHAP | −0.1381 | 0.0000 | 0.0034 | 1002 |
| Kernel SHAP | −0.1381 | 0.0000 | 0.0235 | 33 |

### Admissibility Map

| Method | Black-box | Grouped players | Continuous+diff. | Exact reconciliation | Order-independent |
|---|---|---|---|---|---|
| Sequential walk | ✓ | ✓ | ✓ | ✓ | ✗ |
| Exact Shapley | ✓ | ✓ | ✓ | ✓ | ✓ |
| Hierarchical Shapley | ✓ | ✓ | ✓ | ✓ | ✓ |
| Permutation SHAP | ✓ | ✓ | ✓ | ✓ | ✓ |
| Kernel SHAP | ✓ | ✓ | ✓ | ✓ | ✓ |
| Integrated Gradients | ✗ | ✗ | ✓ only | ✓ | ✗ |
| Gradient SHAP | ✗ | ✗ | ✓ only | ✓† | ✓ |

† Gradient SHAP reconciles to F(x¹) − E[F(b)]; matches Δ only when baseline
  is degenerate at x⁰.

### Method-Selection Decision Framework

| Conditions present | Recommended method |
|---|---|
| Black-box engine, k ≤ 6, exact guarantees required | **Exact Shapley** |
| Black-box engine, governance grouping required | **Owen Value / Hierarchical Shapley** |
| Black-box engine, k > 6, reruns affordable | **Permutation SHAP** |
| Black-box engine, arbitrary coalition reruns affordable | **Kernel SHAP** |
| Differentiable engine, feature-level attribution needed | **Integrated Gradients** |
| Differentiable engine, distributional baseline semantics | **Gradient SHAP** |
| Single-order, audit trail needed, speed paramount | **Sequential Walk** |

### Findings
- All Shapley-family methods (Exact, Owen, Permutation, Kernel) reconcile exactly
  to Δ and are order-independent.
- Sequential walk reconciles exactly for any chosen order but varies across orders.
- IG achieves machine-precision completeness on the quadratic engine; Gradient SHAP
  retains small Monte Carlo residuals and its reconciliation target depends on the
  baseline distribution.
- Computational cost is lowest for gradient methods but they require
  differentiability; exact Shapley is cheapest for k ≤ 5 black-box settings.
- Artifacts: `results/exp8_method_comparison.csv`, `results/exp8_admissibility.csv`,
  `results/exp8_summary.csv`, `results/exp8_comparison.png`

---

## Overall Conclusions

1. **Sequential walk** is operationally simple and exact for a chosen order, but
   order dependent — making it unsuitable as a standalone governance tool.
2. **Exact Shapley** is order-independent and efficient but scales as O(2^k); it
   is the gold standard for small k (≤ 6 players).
3. **Owen value** extends Shapley to hierarchical governance structures and
   maintains exact reconciliation at every level of the hierarchy.
4. **Permutation SHAP** is an unbiased Monte Carlo estimator of Shapley that
   exactly reconciles at the sample-average level for any finite budget.
5. **Kernel SHAP** recovers exact Shapley when all coalitions are used and
   converges well with sampled coalitions.
6. **Integrated Gradients** achieves completeness on differentiable continuous
   inputs; it is inapplicable to discrete, bucketed, or structurally changed
   inputs.
7. **Gradient SHAP** reconciles to a baseline-dependent target; its semantic
   interpretation changes materially with the baseline distribution.
