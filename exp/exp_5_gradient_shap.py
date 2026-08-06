"""
Experiment 5: Gradient SHAP Under Alternative Baseline Distributions.

Validates:
  1. With degenerate baseline at x⁰: Σ GradSHAP_i ≈ Δ.
  2. With broader baseline: target = F(x¹) - E[F(b)] ≠ Δ.
  3. Monte Carlo variability decreases as R increases.
  4. Attribution signs/magnitudes change across baseline choices.

Outputs saved to results/:
  - exp5_gradshap_baseline_comparison.csv
  - exp5_gradshap_convergence.csv
  - exp5_gradshap_convergence.png
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.synthetic_data import make_run_pair
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.gradient_shap import GradientShapRunner

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment_5() -> dict:
    """Run Experiment 5: Gradient SHAP."""
    print("=" * 60)
    print("Experiment 5: Gradient SHAP / Expected Gradients")
    print("=" * 60)

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    gs_runner = GradientShapRunner(engine, builder)

    print(f"\nΔ = F(x¹) - F(x⁰) = {gs_runner.delta:.6f}")
    print(f"F(x¹) = {gs_runner.f1:.6f}")

    # --- Degenerate baseline (should reconcile to Δ) ---
    result_deg = gs_runner.compute(n_draws=500, baseline_type="degenerate", seed=42)
    print(f"\nDegenerate baseline (x⁰):")
    print(f"  Reconciliation target: {result_deg.reconciliation_target:.6f}")
    print(f"  Σ GradSHAP_i:          {result_deg.total_attribution:.6f}")
    print(f"  Completeness residual: {result_deg.completeness_residual:.2e}")
    assert result_deg.completeness_residual < 0.1 * abs(gs_runner.delta), (
        "Degenerate baseline residual too large"
    )
    print("  ✓ Degenerate baseline reconciles approximately to Δ")

    # --- Gaussian baseline (target ≠ Δ) ---
    result_gauss = gs_runner.compute(n_draws=500, baseline_type="gaussian", seed=42)
    print(f"\nGaussian baseline:")
    print(f"  Reconciliation target: {result_gauss.reconciliation_target:.6f}")
    print(f"  Σ GradSHAP_i:          {result_gauss.total_attribution:.6f}")
    print(f"  Completeness residual: {result_gauss.completeness_residual:.2e}")

    # --- Baseline comparison table ---
    cmp_df = gs_runner.baseline_comparison(n_draws=500, seed=42)
    print("\nBaseline Comparison (attributions per feature):")
    print(cmp_df.round(6).to_string())
    cmp_df.to_csv(os.path.join(RESULTS_DIR, "exp5_gradshap_baseline_comparison.csv"))

    # --- Convergence study (degenerate baseline) ---
    conv_df = gs_runner.convergence_study(
        baseline_type="degenerate",
        draw_sizes=[10, 25, 50, 100, 250, 500],
        n_seeds=5,
    )
    mean_residual_by_size = (
        conv_df.groupby("n_draws")["completeness_residual"].mean().reset_index()
    )
    print("\nMean completeness residual by n_draws (degenerate baseline):")
    print(mean_residual_by_size.round(6).to_string(index=False))
    conv_df.to_csv(os.path.join(RESULTS_DIR, "exp5_gradshap_convergence.csv"), index=False)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: attribution comparison across baselines
    ax = axes[0]
    for col in cmp_df.columns:
        ax.plot(range(len(cmp_df)), cmp_df[col].values, marker="o", label=col, alpha=0.8)
    ax.set_xticks(range(len(cmp_df)))
    ax.set_xticklabels([f.replace("_", "\n") for f in cmp_df.index], fontsize=6)
    ax.set_ylabel("GradSHAP Attribution")
    ax.set_title("Baseline Comparison")
    ax.legend(fontsize=7)
    ax.axhline(0, color="black", linewidth=0.5)

    # Right: convergence of residual
    ax = axes[1]
    for seed_val, grp in conv_df.groupby("seed"):
        ax.plot(grp["n_draws"], grp["completeness_residual"],
                alpha=0.4, linewidth=1, color="steelblue")
    ax.plot(mean_residual_by_size["n_draws"], mean_residual_by_size["completeness_residual"],
            color="red", linewidth=2, label="mean")
    ax.set_xlabel("Number of MC Draws R")
    ax.set_ylabel("Completeness Residual")
    ax.set_title("GradSHAP Convergence (degenerate baseline)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Exp 5: Gradient SHAP  |  Δ = {gs_runner.delta:.4f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_gradshap_convergence.png"), dpi=120)
    plt.close()
    print("\nFigure saved: results/exp5_gradshap_convergence.png")

    return {
        "delta": gs_runner.delta,
        "degenerate_residual_R500": result_deg.completeness_residual,
        "gaussian_residual_R500": result_gauss.completeness_residual,
        "reconciliation_target_degenerate": result_deg.reconciliation_target,
        "reconciliation_target_gaussian": result_gauss.reconciliation_target,
    }


if __name__ == "__main__":
    metrics = run_experiment_5()
    print("\nExperiment 5 complete.")
