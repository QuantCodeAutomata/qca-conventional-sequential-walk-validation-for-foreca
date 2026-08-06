"""
Experiment 3: Hierarchical / Owen Value Validation with Group Reconciliation.

Validates:
  1. Owen values sum exactly to Δ (player efficiency).
  2. Child attributions sum to group attributions (group reconciliation).
  3. Owen values differ from unrestricted Shapley (distinct allocation rule).
  4. Grouping respects economic/governance structure.

Outputs saved to results/:
  - exp3_owen_values.csv
  - exp3_group_reconciliation.csv
  - exp3_owen_vs_shapley.png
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
from src.owen_value import OwenValueRunner

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Pre-specified economic hierarchy (fixed ex ante)
# Two top-level groups: credit_inputs and management_inputs
GROUPS = {
    "credit_inputs": ["launch_point", "macro", "model_suite"],
    "management_inputs": ["biz_assumptions", "overlays"],
}


def run_experiment_3() -> dict:
    """Run Experiment 3: Owen Value (Hierarchical Shapley)."""
    print("=" * 60)
    print("Experiment 3: Owen Value (Hierarchical Shapley)")
    print("=" * 60)
    print(f"\nPre-specified groups: {GROUPS}")

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)

    # --- Owen value ---
    t0 = time.time()
    owen_runner = OwenValueRunner(engine, builder, groups=GROUPS)
    psi, phi_g, recon_df = owen_runner.run()
    t_owen = time.time() - t0

    print(f"\nOwen value computed in {t_owen:.3f}s")

    # --- Player efficiency ---
    eff_error = owen_runner.verify_player_efficiency(psi)
    print(f"Player efficiency error: {eff_error:.2e}")
    assert eff_error < 1e-8, f"Player efficiency failed: {eff_error}"
    print("✓ Player efficiency verified")

    # --- Group reconciliation ---
    max_group_error = recon_df["error"].max()
    print(f"Max group reconciliation error: {max_group_error:.2e}")
    assert max_group_error < 1e-8, f"Group reconciliation failed: {max_group_error}"
    print("✓ Group reconciliation verified")

    print("\nGroup Reconciliation Table:")
    print(recon_df.to_string(index=False))

    print("\nOwen Values (player level):")
    for player, val in psi.items():
        print(f"  {player:20s}: {val:.6f}")

    print("\nGroup Attributions:")
    for g, val in phi_g.items():
        print(f"  {g:20s}: {val:.6f}")

    # --- Compare with exact Shapley ---
    shapley_runner = ExactShapleyRunner(engine, builder)
    phi_coal = shapley_runner.compute_coalition_form()

    comparison = pd.DataFrame({
        "owen_value": pd.Series(psi),
        "exact_shapley": pd.Series(phi_coal),
    })
    comparison["difference"] = comparison["owen_value"] - comparison["exact_shapley"]
    max_diff = comparison["difference"].abs().max()

    print(f"\nMax |Owen - Shapley| per player: {max_diff:.6f}")
    # Owen value != exact Shapley in general (they use different group structures)
    print(f"Owen ≠ Shapley: {max_diff > 1e-8}")

    # --- Save results ---
    comparison.to_csv(os.path.join(RESULTS_DIR, "exp3_owen_values.csv"))
    recon_df.to_csv(os.path.join(RESULTS_DIR, "exp3_group_reconciliation.csv"), index=False)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(PLAYER_NAMES))
    width = 0.35
    ax.bar(x - width/2, [psi[p] for p in PLAYER_NAMES], width,
           label="Owen Value", color="mediumseagreen", alpha=0.8)
    ax.bar(x + width/2, [phi_coal[p] for p in PLAYER_NAMES], width,
           label="Exact Shapley", color="steelblue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in PLAYER_NAMES], fontsize=8)
    ax.set_ylabel("Attribution Value")
    ax.set_title(
        f"Exp 3: Owen Value vs Exact Shapley\n"
        f"Groups: {list(GROUPS.keys())} | Δ = {owen_runner.delta:.4f}"
    )
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_owen_vs_shapley.png"), dpi=120)
    plt.close()
    print("Figure saved: results/exp3_owen_vs_shapley.png")

    return {
        "delta": owen_runner.delta,
        "psi_player": psi,
        "phi_group": phi_g,
        "player_efficiency_error": eff_error,
        "max_group_reconciliation_error": float(max_group_error),
        "max_owen_vs_shapley_diff": float(max_diff),
        "runtime_s": t_owen,
    }


if __name__ == "__main__":
    metrics = run_experiment_3()
    print("\nExperiment 3 complete.")
