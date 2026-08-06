"""
Experiment 8: Cross-Method Benchmarking, Admissibility Mapping, and Scaling.

Runs all 7 attribution methods on the same run pair and generates:
  - Method comparison table (attributions per player per method).
  - Reconciliation error summary.
  - Admissibility map.
  - Attribution convergence for approximate methods.
  - Comprehensive comparison plot.

Outputs saved to results/:
  - exp8_method_comparison.csv
  - exp8_summary.csv
  - exp8_admissibility.csv
  - exp8_comparison.png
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
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.synthetic_data import make_run_pair, PLAYER_NAMES
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.sequential_walk import SequentialWalkRunner
from src.exact_shapley import ExactShapleyRunner
from src.owen_value import OwenValueRunner
from src.integrated_gradients import IGRunner
from src.gradient_shap import GradientShapRunner
from src.permutation_shap import PermutationShapRunner
from src.kernel_shap import KernelShapFitter
from src.diagnostics import DiagnosticsCollector

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

GROUPS = {
    "credit_inputs": ["launch_point", "macro", "model_suite"],
    "management_inputs": ["biz_assumptions", "overlays"],
}


def _time_method(fn) -> tuple:
    """Run fn(), return (result, elapsed_s)."""
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def run_experiment_8() -> dict:
    """Run Experiment 8: Cross-Method Benchmarking."""
    print("=" * 60)
    print("Experiment 8: Cross-Method Benchmarking")
    print("=" * 60)

    run0, run1 = make_run_pair(seed=42)
    engine = ForecastEngine(seed=0)
    builder = HybridBuilder(run0, run1)
    collector = DiagnosticsCollector()

    f0 = engine.evaluate(builder.x0)
    f1 = engine.evaluate(builder.x1)
    delta = f1 - f0
    print(f"\nF(x⁰) = {f0:.6f}, F(x¹) = {f1:.6f}, Δ = {delta:.6f}")

    # ----------------------------------------------------------------
    # Method 1: Sequential Walk (use natural order and 5 random orders)
    # ----------------------------------------------------------------
    print("\n[1] Sequential Walk ...")
    sw_runner = SequentialWalkRunner(engine, builder)
    natural = list(PLAYER_NAMES)
    rng = np.random.default_rng(99)
    extra_perms = [list(rng.permutation(PLAYER_NAMES)) for _ in range(4)]
    all_perms = [natural] + extra_perms

    (results_sw, _), t_sw = _time_method(
        lambda: (sw_runner.run_multiple_walks(all_perms), None)
    )
    results_sw = results_sw[0]  # take natural order result
    # Average over orders as a summary
    walk_results = sw_runner.run_multiple_walks(all_perms)
    avg_sw = {}
    for p in PLAYER_NAMES:
        avg_sw[p] = float(np.mean([r.step_contributions[p] for r in walk_results]))

    collector.add(
        method="sequential_walk",
        attributions=results_sw.step_contributions,
        delta=delta,
        total_gap=sum(results_sw.step_contributions.values()),
        runtime_s=t_sw,
        n_evaluations=engine.cache_stats()["total_calls"],
    )

    # ----------------------------------------------------------------
    # Method 2: Exact Shapley
    # ----------------------------------------------------------------
    print("[2] Exact Shapley ...")
    engine2 = ForecastEngine(seed=0)
    builder2 = HybridBuilder(run0, run1)
    ex_runner = ExactShapleyRunner(engine2, builder2)
    phi_exact, t_exact = _time_method(ex_runner.compute_coalition_form)
    n_eval_exact = ex_runner.cache.evaluation_count()

    collector.add(
        method="exact_shapley",
        attributions=phi_exact,
        delta=delta,
        total_gap=sum(phi_exact.values()),
        runtime_s=t_exact,
        n_evaluations=n_eval_exact,
    )

    # ----------------------------------------------------------------
    # Method 3: Hierarchical Shapley (Owen Value)
    # ----------------------------------------------------------------
    print("[3] Owen Value ...")
    engine3 = ForecastEngine(seed=0)
    builder3 = HybridBuilder(run0, run1)
    ow_runner = OwenValueRunner(engine3, builder3, groups=GROUPS)

    def _run_owen():
        psi, phi_g, _ = ow_runner.run()
        return psi

    psi_owen, t_owen = _time_method(_run_owen)
    collector.add(
        method="hierarchical_shapley",
        attributions=psi_owen,
        delta=delta,
        total_gap=sum(psi_owen.values()),
        runtime_s=t_owen,
        n_evaluations=engine3.cache_stats()["total_calls"],
    )

    # ----------------------------------------------------------------
    # Method 4: Integrated Gradients
    # ----------------------------------------------------------------
    print("[4] Integrated Gradients ...")
    engine4 = ForecastEngine(seed=0)
    builder4 = HybridBuilder(run0, run1)
    ig_runner = IGRunner(engine4, builder4)
    ig_result, t_ig = _time_method(lambda: ig_runner.compute(n_steps=200))

    # Expand IG attributions back to full player set (non-admissible = 0)
    ig_attrs = {p: 0.0 for p in PLAYER_NAMES}
    for f, v in ig_result.attributions.items():
        # Map feature → player for display purposes
        for p in PLAYER_NAMES:
            if p in f:
                ig_attrs[p] = ig_attrs.get(p, 0.0) + v
    ig_total = sum(ig_result.attributions.values())

    collector.add(
        method="integrated_gradients",
        attributions=ig_attrs,
        delta=ig_runner.delta_cont,
        total_gap=ig_total,
        runtime_s=t_ig,
        n_evaluations=engine4.cache_stats()["total_calls"],
        extra={"completeness_residual": ig_result.completeness_residual},
    )

    # ----------------------------------------------------------------
    # Method 5: Gradient SHAP
    # ----------------------------------------------------------------
    print("[5] Gradient SHAP ...")
    engine5 = ForecastEngine(seed=0)
    builder5 = HybridBuilder(run0, run1)
    gs_runner = GradientShapRunner(engine5, builder5)
    gs_result, t_gs = _time_method(
        lambda: gs_runner.compute(n_draws=300, baseline_type="degenerate", seed=42)
    )

    gs_attrs = {p: 0.0 for p in PLAYER_NAMES}
    for f, v in gs_result.attributions.items():
        for p in PLAYER_NAMES:
            if p in f:
                gs_attrs[p] = gs_attrs.get(p, 0.0) + v
    gs_total = sum(gs_result.attributions.values())

    collector.add(
        method="gradient_shap",
        attributions=gs_attrs,
        delta=gs_runner.delta,
        total_gap=gs_total,
        runtime_s=t_gs,
        n_evaluations=engine5.cache_stats()["total_calls"],
        extra={"completeness_residual": gs_result.completeness_residual},
    )

    # ----------------------------------------------------------------
    # Method 6: Permutation SHAP
    # ----------------------------------------------------------------
    print("[6] Permutation SHAP ...")
    engine6 = ForecastEngine(seed=0)
    builder6 = HybridBuilder(run0, run1)
    ps_runner = PermutationShapRunner(engine6, builder6)
    ps_result, t_ps = _time_method(
        lambda: ps_runner.compute(n_samples=200, seed=0, paired=True)
    )
    mean_se = float(np.mean(list(ps_result.std_errors.values())))

    collector.add(
        method="permutation_shap",
        attributions=ps_result.attributions,
        delta=delta,
        total_gap=ps_result.total_attribution,
        runtime_s=t_ps,
        n_evaluations=engine6.cache_stats()["total_calls"],
        extra={"std_error_mean": mean_se},
    )

    # ----------------------------------------------------------------
    # Method 7: Kernel SHAP
    # ----------------------------------------------------------------
    print("[7] Kernel SHAP ...")
    engine7 = ForecastEngine(seed=0)
    builder7 = HybridBuilder(run0, run1)
    ks_fitter = KernelShapFitter(engine7, builder7)
    ks_result, t_ks = _time_method(
        lambda: ks_fitter.compute(n_coalitions=100, seed=42, complementary_pairs=True)
    )

    collector.add(
        method="kernel_shap",
        attributions=ks_result.attributions,
        delta=delta,
        total_gap=ks_result.total_attribution,
        runtime_s=t_ks,
        n_evaluations=engine7.cache_stats()["total_calls"],
        extra={"r_squared": ks_result.r_squared},
    )

    # ----------------------------------------------------------------
    # Summary tables and plots
    # ----------------------------------------------------------------
    comp_table = collector.attribution_comparison_table()
    summary_table = collector.summary_table()
    admissibility = collector.admissibility_table()

    print("\n--- Attribution Comparison Table ---")
    print(comp_table.round(4).to_string())
    print("\n--- Summary Table ---")
    print(summary_table[["total_attribution", "delta", "reconciliation_error",
                          "runtime_s", "n_evaluations"]].round(4).to_string())
    print("\n--- Admissibility Map ---")
    print(admissibility.to_string())

    comp_table.to_csv(os.path.join(RESULTS_DIR, "exp8_method_comparison.csv"))
    summary_table.to_csv(os.path.join(RESULTS_DIR, "exp8_summary.csv"))
    admissibility.to_csv(os.path.join(RESULTS_DIR, "exp8_admissibility.csv"))

    # ----------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------
    methods = comp_table.columns.tolist()
    n_methods = len(methods)
    colors = list(mcolors.TABLEAU_COLORS.values())[:n_methods]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: attribution heatmap
    ax = axes[0]
    im = ax.imshow(comp_table.values.astype(float), aspect="auto",
                   cmap="RdYlGn", interpolation="nearest")
    ax.set_xticks(range(n_methods))
    ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=7)
    ax.set_yticks(range(len(PLAYER_NAMES)))
    ax.set_yticklabels(PLAYER_NAMES, fontsize=8)
    ax.set_title("Attribution Heatmap\n(rows=players, cols=methods)")
    plt.colorbar(im, ax=ax, fraction=0.046)
    # Annotate cells
    for i in range(len(PLAYER_NAMES)):
        for j in range(n_methods):
            val = comp_table.iloc[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6)

    # Right: reconciliation errors
    ax = axes[1]
    summary_sub = summary_table[["reconciliation_error"]].copy()
    summary_sub["reconciliation_error"] = summary_sub["reconciliation_error"].astype(float)
    ax.barh(summary_sub.index, summary_sub["reconciliation_error"],
            color=colors)
    ax.set_xlabel("Reconciliation Error |Σφ - Δ|")
    ax.set_title("Reconciliation Errors by Method")
    ax.axvline(0, color="black", linewidth=0.5)
    for i, (method, row) in enumerate(summary_sub.iterrows()):
        ax.text(row["reconciliation_error"] + 1e-6, i,
                f"{row['reconciliation_error']:.2e}", va="center", fontsize=7)

    fig.suptitle(f"Exp 8: Cross-Method Benchmarking  |  Δ = {delta:.4f}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp8_comparison.png"), dpi=120)
    plt.close()
    print("\nFigure saved: results/exp8_comparison.png")

    return {
        "delta": delta,
        "methods": methods,
        "reconciliation_errors": summary_table["reconciliation_error"].to_dict(),
        "runtimes_s": summary_table["runtime_s"].to_dict(),
    }


if __name__ == "__main__":
    metrics = run_experiment_8()
    print("\nExperiment 8 complete.")
