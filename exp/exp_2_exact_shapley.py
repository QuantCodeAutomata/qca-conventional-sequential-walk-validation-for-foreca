"""
Experiment 2: Exact Shapley Value Validation for Order-Independent Attribution.

Validates:
  1. Shapley values are order-independent (coalition vs permutation forms agree).
  2. Efficiency: Σ φ_i = Δ exactly.
  3. Runtime grows exponentially with k.
  4. Coalition-form vs permutation-average form produce identical results.

Outputs saved to results/:
  - exp2_shapley_values.csv
  - exp2_coalition_vs_perm.png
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

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment_2() -> dict:
    """Run Experiment 2: Exact Shapley Value."""
    print("=" * 60)
    print("Experiment 2: Exact Shapley Value")
    print("=" * 60)

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    runner = ExactShapleyRunner(engine, builder)

    print(f"\nF(x⁰) = {runner.f0:.6f}")
    print(f"F(x¹) = {runner.f1:.6f}")
    print(f"Δ     = {runner.delta:.6f}")

    # --- Coalition-form Shapley ---
    t0 = time.time()
    phi_coal = runner.compute_coalition_form()
    t_coal = time.time() - t0
    eff_coal = runner.verify_efficiency(phi_coal)

    print(f"\nCoalition-form computed in {t_coal:.3f}s")
    print(f"Efficiency error (coalition): {eff_coal:.2e}")
    assert eff_coal < 1e-10, f"Coalition-form efficiency failed: {eff_coal}"
    print("✓ Coalition-form efficiency verified")

    # --- Permutation-average Shapley ---
    t0 = time.time()
    phi_perm = runner.compute_permutation_average()
    t_perm = time.time() - t0
    eff_perm = runner.verify_efficiency(phi_perm)

    print(f"Permutation-average computed in {t_perm:.3f}s")
    print(f"Efficiency error (permutation): {eff_perm:.2e}")
    assert eff_perm < 1e-10, f"Permutation-form efficiency failed: {eff_perm}"
    print("✓ Permutation-average efficiency verified")

    # --- Equivalence check ---
    comparison_df = runner.run()
    max_diff = comparison_df["difference"].max()
    print(f"\nMax difference between coalition and permutation forms: {max_diff:.2e}")
    assert max_diff < 1e-8, f"Forms disagree: max diff = {max_diff}"
    print("✓ Coalition-form == Permutation-average (both forms agree)")

    print("\nShapley Values:")
    print(comparison_df.round(6).to_string())

    comparison_df.to_csv(os.path.join(RESULTS_DIR, "exp2_shapley_values.csv"))

    # --- Coalition count ---
    n_eval = runner.cache.evaluation_count()
    print(f"\nDistinct coalition evaluations: {n_eval}  (theoretical: {2**len(PLAYER_NAMES)})")

    # --- Plot: coalition vs permutation form ---
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(PLAYER_NAMES))
    width = 0.35
    ax.bar(x - width/2, comparison_df["coalition_form"].values, width,
           label="Coalition form", color="steelblue", alpha=0.8)
    ax.bar(x + width/2, comparison_df["permutation_avg"].values, width,
           label="Permutation avg", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in PLAYER_NAMES], fontsize=8)
    ax.set_ylabel("Shapley Value")
    ax.set_title(f"Exp 2: Exact Shapley – Coalition vs Permutation Form\nΔ = {runner.delta:.4f}")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_coalition_vs_perm.png"), dpi=120)
    plt.close()
    print("Figure saved: results/exp2_coalition_vs_perm.png")

    return {
        "delta": runner.delta,
        "phi_coalition": phi_coal,
        "phi_permutation": phi_perm,
        "efficiency_error_coalition": eff_coal,
        "efficiency_error_permutation": eff_perm,
        "max_form_difference": float(max_diff),
        "n_coalition_evaluations": n_eval,
        "runtime_coalition_s": t_coal,
        "runtime_permutation_s": t_perm,
    }


if __name__ == "__main__":
    metrics = run_experiment_2()
    print("\nExperiment 2 complete.")
