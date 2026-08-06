"""
Integrated Gradients Attribution for Continuous/Differentiable Inputs (Exp 4).

Computes Integrated Gradients (Sundararajan et al., 2017):

  IG_i = (x_i¹ - x_i⁰) × ∫_0^1  ∂F/∂x_i (x⁰ + α(x¹ - x⁰)) dα

Approximated numerically using M_IG equally spaced quadrature points:

  ÎG_i = (x_i¹ - x_i⁰) × (1/M_IG) Σ_{r=1}^{M_IG}  ∂F/∂x_i(x(α_r))

Completeness residual: ε_IG = Δ_cont - Σ_i ÎG_i → 0 as M_IG → ∞.

Valid only for continuous, differentiable forecast inputs.  Discrete or
bucketed inputs are explicitly excluded.

# Custom — Context7 found no library equivalent for analytic-gradient IG
# on archived hybrid forecast inputs in a CCAR/CECL setting.
# Captum would be used for PyTorch models; here we use analytic gradients
# from the quadratic forecast engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import ALL_FEATURES


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class IGResult:
    """Results from one Integrated Gradients run."""

    n_steps: int
    attributions: Dict[str, float]    # feature → IG attribution
    delta_cont: float                  # Δ_cont = F(x¹) - F(x⁰)
    total_attribution: float           # Σ_i ÎG_i
    completeness_residual: float       # |Δ_cont - Σ_i ÎG_i|
    path: str = "straight_line"


# ---------------------------------------------------------------------------
# Integrated Gradients Runner
# ---------------------------------------------------------------------------

class IGRunner:
    """
    Computes Integrated Gradients attributions for differentiable forecast inputs.

    Parameters
    ----------
    engine : ForecastEngine
        Must expose a gradient(x) method (analytic or auto-diff).
    builder : HybridBuilder
        Defines the interpolation endpoints x⁰ and x¹.
    admissible_features : list of str, optional
        Subset of features considered continuous and differentiable.
        Defaults to ALL_FEATURES (the synthetic engine is fully differentiable).
    """

    def __init__(
        self,
        engine: ForecastEngine,
        builder: HybridBuilder,
        admissible_features: List[str] | None = None,
    ) -> None:
        self.engine = engine
        self.builder = builder
        if admissible_features is None:
            self.admissible_features = ALL_FEATURES
        elif len(admissible_features) == 0:
            raise ValueError(
                "admissible_features must not be empty; pass None to use all features"
            )
        else:
            self.admissible_features = admissible_features
        self.admissible_idx = [ALL_FEATURES.index(f) for f in self.admissible_features]

        # Restrict x0, x1 to admissible features
        self.x0_full = builder.x0.copy()
        self.x1_full = builder.x1.copy()

        # For the continuous-subset experiment, hold non-admissible fixed at x0
        self.x0_cont = self._restrict(builder.x0)
        self.x1_cont = self._restrict(builder.x1)

        self.f0_cont = engine.evaluate(self.x0_cont)
        self.f1_cont = engine.evaluate(self.x1_cont)
        self.delta_cont = self.f1_cont - self.f0_cont

    def _restrict(self, x_full: np.ndarray) -> np.ndarray:
        """
        Return a vector equal to x0_full but with admissible features replaced
        by the given x_full values.  Non-admissible features stay at x0.
        """
        x_out = self.x0_full.copy()
        for idx, feat in zip(self.admissible_idx, self.admissible_features):
            x_out[idx] = x_full[idx]
        return x_out

    # ------------------------------------------------------------------
    # Core IG computation
    # ------------------------------------------------------------------

    def compute(self, n_steps: int = 50) -> IGResult:
        """
        Compute Integrated Gradients using trapezoidal quadrature.

        Parameters
        ----------
        n_steps : int
            Number of equally spaced integration points M_IG.

        Returns
        -------
        IGResult
        """
        # Interpolation alphas: 1/M, 2/M, …, 1  (exclude α=0 for trapezoidal)
        alphas = np.linspace(0.0, 1.0, n_steps + 1)  # M+1 points for trapezoidal

        # Accumulate gradient at each alpha
        grad_sum = np.zeros(len(ALL_FEATURES))
        for alpha in alphas:
            x_alpha = self.x0_cont + alpha * (self.x1_cont - self.x0_cont)
            grad_sum += self.engine.gradient(x_alpha)

        # Trapezoidal correction: subtract half of endpoint gradients
        g0 = self.engine.gradient(self.x0_cont)
        g1 = self.engine.gradient(self.x1_cont)
        grad_avg = (grad_sum - 0.5 * g0 - 0.5 * g1) / n_steps

        # IG_i = (x_i¹ - x_i⁰) × path-averaged gradient
        dx = self.x1_cont - self.x0_cont
        ig_full = dx * grad_avg

        # Restrict to admissible features
        attributions: Dict[str, float] = {}
        for feat in self.admissible_features:
            idx = ALL_FEATURES.index(feat)
            attributions[feat] = float(ig_full[idx])

        total_attr = sum(attributions.values())
        residual = abs(self.delta_cont - total_attr)

        return IGResult(
            n_steps=n_steps,
            attributions=attributions,
            delta_cont=self.delta_cont,
            total_attribution=total_attr,
            completeness_residual=residual,
            path="straight_line",
        )

    # ------------------------------------------------------------------
    # Convergence analysis
    # ------------------------------------------------------------------

    def convergence_study(
        self, step_sizes: List[int] | None = None
    ) -> pd.DataFrame:
        """
        Compute IG for increasing M_IG and track completeness residual.

        Parameters
        ----------
        step_sizes : list of int, optional
            Values of M_IG to test.  Defaults to [5, 10, 20, 50, 100, 200].

        Returns
        -------
        pd.DataFrame with columns [n_steps, completeness_residual, total_attribution].
        """
        if step_sizes is None:
            step_sizes = [5, 10, 20, 50, 100, 200]

        records = []
        for m in step_sizes:
            result = self.compute(n_steps=m)
            records.append({
                "n_steps": m,
                "completeness_residual": result.completeness_residual,
                "total_attribution": result.total_attribution,
                "delta_cont": result.delta_cont,
            })
        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Inadmissible-input stress test
    # ------------------------------------------------------------------

    def stress_test_discrete(self, n_steps: int = 50) -> Dict[str, float]:
        """
        Simulate IG on a bucketed/discrete version of x0 and x1.

        Buckets continuous values to nearest 0.1 before applying IG.
        The completeness residual should be higher, illustrating method
        limitations on non-differentiable inputs.

        Returns
        -------
        dict with keys 'completeness_residual' and 'total_attribution'.
        """
        # Discretise inputs by rounding to nearest 0.1
        x0_discrete = np.round(self.x0_cont, 1)
        x1_discrete = np.round(self.x1_cont, 1)

        dx = x1_discrete - x0_discrete
        alphas = np.linspace(0.0, 1.0, n_steps + 1)

        grad_sum = np.zeros(len(ALL_FEATURES))
        for alpha in alphas:
            x_alpha = x0_discrete + alpha * (x1_discrete - x0_discrete)
            grad_sum += self.engine.gradient(x_alpha)

        g0 = self.engine.gradient(x0_discrete)
        g1 = self.engine.gradient(x1_discrete)
        grad_avg = (grad_sum - 0.5 * g0 - 0.5 * g1) / n_steps
        ig_full = dx * grad_avg

        total_attr = float(ig_full.sum())
        f0_d = self.engine.evaluate(x0_discrete)
        f1_d = self.engine.evaluate(x1_discrete)
        delta_d = f1_d - f0_d
        residual = abs(delta_d - total_attr)
        return {"completeness_residual": residual, "total_attribution": total_attr,
                "delta_discrete": delta_d}
