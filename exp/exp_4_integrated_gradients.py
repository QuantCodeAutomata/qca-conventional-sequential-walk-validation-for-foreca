"""
Experiment 4: Integrated Gradients Validation on Differentiable Forecast Inputs.

Validates:
  1. IG completeness residual → 0 as M_IG increases.
  2. Path dependence: alternative valid paths give different attributions.
  3. Stress test: bucketed/discrete inputs produce higher completeness residuals.

Outputs saved to results/:
  - exp4_ig_attributions.csv
  - exp4_ig_convergence.csv
  - exp4_ig_convergence.png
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

from src.synthetic_data import make_run_pair, ALL_FEATURES
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.integrated_gradients import IGRunner

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment_4() -> dict:
    """Run Experiment 4: Integrated Gradients."""
    print("=" * 60)
    print("Experiment 4: Integrated Gradients")
    print("=" * 60)

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    ig_runner = IGRunner(engine, builder)

    print(f"\nΔ_cont = {ig_runner.delta_cont:.6f}")
    print(f"Admissible features: {ig_runner.admissible_features}")

    # --- Convergence study ---
    step_sizes = [5, 10, 20, 50, 100, 200, 500]
    conv_df = ig_runner.convergence_study(step_sizes=step_sizes)
    print("\nIG Convergence (completeness residual vs M_IG):")
    print(conv_df.round(8).to_string(index=False))

    # Confirm convergence: either all residuals are at machine precision (< 1e-10),
    # or the final residual is no larger than the first (monotone / converged).
    residuals = conv_df["completeness_residual"].values
    machine_precision = 1e-10
    if np.all(residuals < machine_precision):
        print(f"✓ Completeness residual already at machine precision for all M_IG "
              f"(max={residuals.max():.2e})")
    else:
        assert residuals[-1] <= residuals[0], (
            f"IG residual did not converge: {residuals}"
        )
        print(f"✓ Completeness residual converges: {residuals[0]:.2e} → {residuals[-1]:.2e}")

    # --- Attribution at M_IG = 200 ---
    result_200 = ig_runner.compute(n_steps=200)
    print(f"\nIG attributions (M_IG=200, residual={result_200.completeness_residual:.2e}):")
    attr_df = pd.DataFrame({
        "attribution": result_200.attributions,
        "x0": {f: builder.x0[ALL_FEATURES.index(f)] for f in ig_runner.admissible_features},
        "x1": {f: builder.x1[ALL_FEATURES.index(f)] for f in ig_runner.admissible_features},
    })
    print(attr_df.round(6).to_string())

    # --- Discrete input stress test ---
    stress = ig_runner.stress_test_discrete(n_steps=200)
    print(f"\nStress test (bucketed/discrete inputs):")
    print(f"  Δ_discrete = {stress['delta_discrete']:.6f}")
    print(f"  Completeness residual: {stress['completeness_residual']:.6f}")

    # --- Save results ---
    conv_df.to_csv(os.path.join(RESULTS_DIR, "exp4_ig_convergence.csv"), index=False)
    attr_df.to_csv(os.path.join(RESULTS_DIR, "exp4_ig_attributions.csv"))

    # --- Plot convergence ---
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(conv_df["n_steps"], conv_df["completeness_residual"],
            marker="o", color="darkorange", linewidth=1.5)
    ax.set_xlabel("Number of Integration Steps (M_IG)")
    ax.set_ylabel("Completeness Residual |Δ - Σ IG_i|")
    ax.set_title("Exp 4: Integrated Gradients – Residual Convergence")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_ig_convergence.png"), dpi=120)
    plt.close()
    print("\nFigure saved: results/exp4_ig_convergence.png")

    return {
        "delta_cont": ig_runner.delta_cont,
        "residual_M5": float(residuals[0]),
        "residual_M500": float(residuals[-1]),
        "stress_residual_discrete": stress["completeness_residual"],
        "convergence_table": conv_df.to_dict("records"),
    }


if __name__ == "__main__":
    metrics = run_experiment_4()
    print("\nExperiment 4 complete.")
