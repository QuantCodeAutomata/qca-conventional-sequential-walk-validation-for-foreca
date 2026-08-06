"""
Experiment 1: Conventional Sequential Walk Validation for Forecast-Gap Attribution.

Validates that:
  1. The sequential walk exactly decomposes Δ = F(x¹) - F(x⁰).
  2. Attribution results change across different permutation orders (order dependence).
  3. Dispersion statistics summarise the variability of each player's contribution.

Outputs saved to results/:
  - exp1_walk_contributions.csv
  - exp1_order_sensitivity.csv
  - exp1_order_sensitivity.png
"""

from __future__ import annotations

import os
import sys
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.synthetic_data import make_run_pair, PLAYER_NAMES
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.sequential_walk import SequentialWalkRunner

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_experiment_1() -> dict:
    """
    Run Experiment 1: Sequential Walk.

    Returns
    -------
    dict with key metrics.
    """
    print("=" * 60)
    print("Experiment 1: Conventional Sequential Walk")
    print("=" * 60)

    # --- Setup ---
    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    runner = SequentialWalkRunner(engine, builder)

    print(f"\nF(x⁰) = {runner.f0:.6f}")
    print(f"F(x¹) = {runner.f1:.6f}")
    print(f"Δ     = {runner.delta:.6f}")

    # --- All k! permutations (k=5 → 120 permutations) ---
    t0 = time.time()
    all_perms = [list(p) for p in itertools.permutations(PLAYER_NAMES)]
    results = runner.run_multiple_walks(permutations=all_perms)
    elapsed = time.time() - t0

    print(f"\nEvaluated {len(results)} permutations in {elapsed:.2f}s")
    print(f"Cache size: {engine.cache_stats()['cache_size']} unique evaluations")

    # --- Verify exact telescoping for every walk ---
    errors = [r.reconciliation_error for r in results]
    max_error = max(errors)
    print(f"\nMax reconciliation error across all walks: {max_error:.2e}")
    assert max_error < 1e-10, f"Reconciliation failed: {max_error}"
    print("✓ All walks telescope exactly to Δ")

    # --- Contributions table ---
    contrib_df = runner.contributions_dataframe(results)
    contrib_df.to_csv(os.path.join(RESULTS_DIR, "exp1_walk_contributions.csv"))

    # --- Order sensitivity summary ---
    sensitivity = runner.order_sensitivity_summary(results)
    sensitivity.to_csv(os.path.join(RESULTS_DIR, "exp1_order_sensitivity.csv"))
    print("\nOrder Sensitivity Summary:")
    print(sensitivity.round(6).to_string())

    # --- Verify order dependence (all players should have range > 0) ---
    for player in PLAYER_NAMES:
        assert sensitivity.loc[player, "range"] > 0, (
            f"Player {player} shows no order dependence – unexpected for nonlinear F"
        )
    print("\n✓ Order dependence confirmed for all players")

    # --- Plot: contribution distributions across permutations ---
    fig, axes = plt.subplots(1, len(PLAYER_NAMES), figsize=(14, 4), sharey=False)
    contrib_cols = [c for c in contrib_df.columns if c != "permutation"]
    for ax, player in zip(axes, contrib_cols):
        ax.hist(contrib_df[player], bins=20, color="steelblue", alpha=0.75, edgecolor="white")
        ax.set_title(player.replace("_", "\n"), fontsize=8)
        ax.set_xlabel("Contribution")
        ax.axvline(contrib_df[player].mean(), color="red", linestyle="--",
                   linewidth=1, label="mean")
    axes[0].set_ylabel("Frequency")
    fig.suptitle("Exp 1: Sequential Walk – Player Contribution Distributions\n"
                 f"(all {len(results)} permutations, Δ = {runner.delta:.4f})",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_order_sensitivity.png"), dpi=120)
    plt.close()
    print("\nFigure saved: results/exp1_order_sensitivity.png")

    return {
        "delta": runner.delta,
        "n_permutations": len(results),
        "max_reconciliation_error": max_error,
        "order_sensitivity": sensitivity.to_dict(),
        "elapsed_s": elapsed,
    }


if __name__ == "__main__":
    metrics = run_experiment_1()
    print("\nExperiment 1 complete.")
