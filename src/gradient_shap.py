"""
Gradient SHAP / Expected Gradients for Forecast-Gap Attribution (Exp 5).

Gradient SHAP (Erion et al., 2021 / Smilkov et al., 2017) is a Monte Carlo
gradient-based attribution.  For R draws:

  r = 1, …, R:
    b^(r) ~ B                      (baseline drawn from distribution B)
    α_r   ~ Uniform[0, 1]
    x̃     = b^(r) + α_r * (x¹ - b^(r))

  GradSHAP_i ≈ (1/R) Σ_r  (x_i¹ - b_i^(r)) * ∂F/∂x_i(x̃^(r))

Reconciliation target depends on baseline distribution B:
  - B degenerate at x⁰  → target is Δ = F(x¹) - F(x⁰)
  - B broader population → target is F(x¹) - E_{b~B}[F(b)]

# Custom — Context7 found no library equivalent for Monte Carlo gradient
# attribution on archived hybrid forecast runs.  Captum.GradientShap
# is for PyTorch tensors; here we use analytic gradients from the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import ALL_FEATURES


# ---------------------------------------------------------------------------
# Baseline samplers
# ---------------------------------------------------------------------------

class BaselineSampler:
    """
    Samples baselines b^(r) from a distribution B.

    Parameters
    ----------
    baseline_type : str
        'degenerate' → always return x⁰.
        'gaussian'   → sample from N(x⁰, diag(σ)) with σ = 0.1*|x⁰|.
        'uniform'    → sample uniformly within [0.5*x⁰, 1.5*x⁰].
    x0 : np.ndarray
        Run-0 input vector (also serves as centre for non-degenerate baselines).
    seed : int
        RNG seed for reproducibility.
    """

    def __init__(
        self,
        baseline_type: str,
        x0: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.baseline_type = baseline_type
        self.x0 = x0.copy()
        self.rng = np.random.default_rng(seed)

        allowed = {"degenerate", "gaussian", "uniform"}
        if baseline_type not in allowed:
            raise ValueError(f"baseline_type must be one of {allowed}")

    def sample(self, n: int = 1) -> np.ndarray:
        """
        Draw n baseline samples.

        Returns
        -------
        np.ndarray, shape (n, n_features)
        """
        if self.baseline_type == "degenerate":
            return np.tile(self.x0, (n, 1))
        elif self.baseline_type == "gaussian":
            sigma = 0.1 * np.abs(self.x0)
            return self.rng.normal(self.x0, sigma, size=(n, len(self.x0)))
        elif self.baseline_type == "uniform":
            lo = np.minimum(0.5 * self.x0, 1.5 * self.x0)
            hi = np.maximum(0.5 * self.x0, 1.5 * self.x0)
            # Avoid zero-width intervals for zero-valued features
            hi = np.where(hi == lo, lo + 1e-8, hi)
            return self.rng.uniform(lo, hi, size=(n, len(self.x0)))
        raise ValueError("unknown baseline_type")

    def expected_forecast(
        self,
        engine: ForecastEngine,
        n_samples: int = 500,
        seed: int = 0,
    ) -> float:
        """
        Estimate E_{b~B}[F(b)] for non-degenerate baselines.
        """
        if self.baseline_type == "degenerate":
            return engine.evaluate(self.x0)
        samples = self.sample(n_samples)
        return float(np.mean([engine.evaluate(b) for b in samples]))


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class GradShapResult:
    """Results from one Gradient SHAP run."""

    n_draws: int
    baseline_type: str
    seed: int
    attributions: Dict[str, float]      # feature → GradSHAP estimate
    total_attribution: float             # Σ_i estimates
    reconciliation_target: float         # F(x¹) - E[F(b)]
    completeness_residual: float         # |total_attribution - target|
    per_draw_contributions: np.ndarray   # shape (R, n_features)


# ---------------------------------------------------------------------------
# Gradient SHAP Runner
# ---------------------------------------------------------------------------

class GradientShapRunner:
    """
    Monte Carlo Gradient SHAP attribution for differentiable forecast inputs.

    Parameters
    ----------
    engine : ForecastEngine
    builder : HybridBuilder
    admissible_features : list of str, optional
        Continuous differentiable feature subset.  Defaults to ALL_FEATURES.
    """

    def __init__(
        self,
        engine: ForecastEngine,
        builder: HybridBuilder,
        admissible_features: List[str] | None = None,
    ) -> None:
        self.engine = engine
        self.builder = builder
        self.admissible_features = admissible_features or ALL_FEATURES
        self.admissible_idx = [ALL_FEATURES.index(f) for f in self.admissible_features]
        self.n_adm = len(self.admissible_features)

        self.x0 = builder.x0.copy()
        self.x1 = builder.x1.copy()
        self.f1 = engine.evaluate(self.x1)
        self.delta = self.f1 - engine.evaluate(self.x0)

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(
        self,
        n_draws: int = 100,
        baseline_type: str = "degenerate",
        seed: int = 42,
    ) -> GradShapResult:
        """
        Estimate Gradient SHAP attributions.

        Parameters
        ----------
        n_draws : int
            Number of Monte Carlo draws R.
        baseline_type : str
            'degenerate' (reconciles to Δ) or 'gaussian'/'uniform' (reconciles
            to F(x¹) - E[F(b)]).
        seed : int
            RNG seed for Monte Carlo draws.

        Returns
        -------
        GradShapResult
        """
        sampler = BaselineSampler(baseline_type, self.x0, seed=seed)
        rng = np.random.default_rng(seed)

        baselines = sampler.sample(n_draws)          # (R, n_features)
        alphas = rng.uniform(0.0, 1.0, size=n_draws) # (R,)

        # Per-draw contributions shape (R, n_adm)
        per_draw = np.zeros((n_draws, self.n_adm))

        for r in range(n_draws):
            b = baselines[r]
            alpha = alphas[r]
            x_tilde = b + alpha * (self.x1 - b)
            grad = self.engine.gradient(x_tilde)

            for j, (feat, idx) in enumerate(
                zip(self.admissible_features, self.admissible_idx)
            ):
                per_draw[r, j] = (self.x1[idx] - b[idx]) * grad[idx]

        attr_arr = per_draw.mean(axis=0)
        attributions = {f: float(attr_arr[j]) for j, f in enumerate(self.admissible_features)}
        total_attr = float(attr_arr.sum())

        # Compute reconciliation target
        e_f_b = sampler.expected_forecast(self.engine)
        reconciliation_target = self.f1 - e_f_b
        residual = abs(total_attr - reconciliation_target)

        return GradShapResult(
            n_draws=n_draws,
            baseline_type=baseline_type,
            seed=seed,
            attributions=attributions,
            total_attribution=total_attr,
            reconciliation_target=reconciliation_target,
            completeness_residual=residual,
            per_draw_contributions=per_draw,
        )

    # ------------------------------------------------------------------
    # Convergence and seed sensitivity
    # ------------------------------------------------------------------

    def convergence_study(
        self,
        baseline_type: str = "degenerate",
        draw_sizes: List[int] | None = None,
        n_seeds: int = 5,
    ) -> pd.DataFrame:
        """
        Study convergence as n_draws increases across multiple seeds.

        Returns
        -------
        pd.DataFrame with columns [n_draws, seed, completeness_residual,
                                    total_attribution, reconciliation_target].
        """
        if draw_sizes is None:
            draw_sizes = [10, 25, 50, 100, 250, 500]

        records = []
        for draws in draw_sizes:
            for seed in range(n_seeds):
                result = self.compute(n_draws=draws, baseline_type=baseline_type, seed=seed)
                records.append({
                    "n_draws": draws,
                    "seed": seed,
                    "completeness_residual": result.completeness_residual,
                    "total_attribution": result.total_attribution,
                    "reconciliation_target": result.reconciliation_target,
                    "baseline_type": baseline_type,
                })
        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Baseline comparison
    # ------------------------------------------------------------------

    def baseline_comparison(
        self,
        n_draws: int = 200,
        baseline_types: List[str] | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Compare attributions and reconciliation across baseline designs.

        Returns
        -------
        pd.DataFrame indexed by feature, with one column per baseline type.
        """
        if baseline_types is None:
            baseline_types = ["degenerate", "gaussian", "uniform"]

        results = {}
        for bt in baseline_types:
            r = self.compute(n_draws=n_draws, baseline_type=bt, seed=seed)
            results[bt] = pd.Series(r.attributions)

        return pd.DataFrame(results)
