"""
Experiment 7: Kernel SHAP Approximation with Coalition-Sampling Stability Analysis.

Validates:
  1. With all coalitions, Kernel SHAP ≈ exact Shapley (no regularisation).
  2. Efficiency constraint enforced: Σ φ_i = Δ.
  3. Stability improves with richer coalition sampling.
  4. Complementary pairs improve numerical stability.

Outputs saved to results/:
  - exp7_kernel_shap.csv
  - exp7_kernel_stability.csv
  - exp7_kernel_shap_stability.png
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

from src.synthetic_data import make_run_pair, PLAYER_NAMES
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.exact_shapley import ExactShapleyRunner
from src.kernel_shap import KernelShapFitter

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment_7() -> dict:
    """Run Experiment 7: Kernel SHAP."""
    print("=" * 60)
    print("Experiment 7: Kernel SHAP Approximation")
    print("=" * 60)

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    fitter = KernelShapFitter(engine, builder)

    # --- Exact Shapley reference ---
    exact_runner = ExactShapleyRunner(engine, builder)
    phi_exact = exact_runner.compute_coalition_form()
    delta = exact_runner.delta

    print(f"\nΔ = {delta:.6f}")

    # --- All coalitions → should reproduce exact Shapley ---
    result_full = fitter.compute(use_all_coalitions=True)
    max_diff_full = max(
        abs(result_full.attributions[p] - phi_exact[p]) for p in PLAYER_NAMES
    )
    print(f"\nAll coalitions ({result_full.n_coalitions_used}):")
    print(f"  Max |KernelSHAP - ExactShapley|: {max_diff_full:.2e}")
    print(f"  Reconciliation error: {result_full.reconciliation_error:.2e}")
    assert result_full.reconciliation_error < 1e-9, (
        f"Efficiency constraint violated: {result_full.reconciliation_error}"
    )
    print("  ✓ Efficiency constraint satisfied")
    assert max_diff_full < 1e-6, (
        f"Full coalition Kernel SHAP deviates from exact Shapley: {max_diff_full}"
    )
    print("  ✓ Full coalition Kernel SHAP reproduces exact Shapley")

    # --- Sampled coalitions (60, 100) ---
    result_60 = fitter.compute(n_coalitions=60, seed=42, complementary_pairs=True)
    result_100 = fitter.compute(n_coalitions=100, seed=42, complementary_pairs=True)
    print(f"\nSampled (60 coalitions):  max diff from exact = "
          f"{max(abs(result_60.attributions[p]-phi_exact[p]) for p in PLAYER_NAMES):.4f}"
          f"  | R² = {result_60.r_squared:.4f}")
    print(f"Sampled (100 coalitions): max diff from exact = "
          f"{max(abs(result_100.attributions[p]-phi_exact[p]) for p in PLAYER_NAMES):.4f}"
          f"  | R² = {result_100.r_squared:.4f}")

    # --- Stability study ---
    stability_df = fitter.stability_study(
        coalition_sizes=[10, 20, 40, 80, 150],
        n_seeds=5,
    )
    print("\nStability Study (mean R² by coalition size):")
    mean_r2 = stability_df.groupby("n_coalitions")["r_squared"].mean().reset_index()
    print(mean_r2.round(4).to_string(index=False))

    # --- Save ---
    result_df = pd.DataFrame({
        "player": PLAYER_NAMES,
        "kernel_shap_all": [result_full.attributions[p] for p in PLAYER_NAMES],
        "kernel_shap_100": [result_100.attributions[p] for p in PLAYER_NAMES],
        "exact_shapley": [phi_exact[p] for p in PLAYER_NAMES],
    })
    result_df.to_csv(os.path.join(RESULTS_DIR, "exp7_kernel_shap.csv"), index=False)
    stability_df.to_csv(os.path.join(RESULTS_DIR, "exp7_kernel_stability.csv"), index=False)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    x = np.arange(len(PLAYER_NAMES))
    width = 0.3
    ax.bar(x - width, [result_full.attributions[p] for p in PLAYER_NAMES], width,
           label="KernelSHAP (all)", color="teal", alpha=0.8)
    ax.bar(x, [result_100.attributions[p] for p in PLAYER_NAMES], width,
           label="KernelSHAP (100)", color="goldenrod", alpha=0.8)
    ax.bar(x + width, [phi_exact[p] for p in PLAYER_NAMES], width,
           label="Exact Shapley", color="steelblue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in PLAYER_NAMES], fontsize=7)
    ax.set_ylabel("Attribution")
    ax.set_title("Kernel SHAP vs Exact Shapley")
    ax.legend(fontsize=7)
    ax.axhline(0, color="black", linewidth=0.5)

    ax = axes[1]
    mean_r2.plot(x="n_coalitions", y="r_squared", ax=ax,
                 marker="o", color="teal", legend=False)
    ax.set_xlabel("Number of Sampled Coalitions")
    ax.set_ylabel("WLS R²")
    ax.set_title("Stability: WLS R² vs Coalition Budget")
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Exp 7: Kernel SHAP  |  Δ = {delta:.4f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp7_kernel_shap_stability.png"), dpi=120)
    plt.close()
    print("\nFigure saved: results/exp7_kernel_shap_stability.png")

    return {
        "delta": delta,
        "max_diff_full_coalitions": float(max_diff_full),
        "reconciliation_error_full": float(result_full.reconciliation_error),
        "n_coalitions_full": result_full.n_coalitions_used,
        "mean_r2_by_size": mean_r2.to_dict("records"),
    }


if __name__ == "__main__":
    metrics = run_experiment_7()
    print("\nExperiment 7 complete.")
