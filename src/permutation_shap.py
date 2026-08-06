"""
Permutation SHAP Monte Carlo Approximation to Exact Shapley (Exp 6).

Estimates Shapley values by averaging per-walk contributions over B uniformly
sampled permutations:

  φ̂_i = (1/B) Σ_{b=1}^{B}  C_i^{π^(b)}

where C_i^{π^(b)} = F(x^{π^(b), j}) - F(x^{π^(b), j-1}) is i's marginal
contribution in walk b at the step j_b(i) where it is switched.

Key properties:
  - By construction, Σ_i C_i^{π^(b)} = Δ  for each walk (telescoping).
  - Hence Σ_i φ̂_i = Δ  exactly at the sample-average level.
  - Unbiased estimator of exact Shapley as B → ∞.

Variance reduction: optional paired (forward + reverse) permutation sampling.

# Custom — Context7 found no library equivalent for permutation SHAP on
# archived hybrid forecast runs (standard shap.KernelExplainer is not
# directly applicable to external forecast-system black-boxes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import PLAYER_NAMES


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PermShapResult:
    """Results from one Permutation SHAP estimation run."""

    n_samples: int
    seed: int
    attributions: Dict[str, float]        # player → φ̂_i
    std_errors: Dict[str, float]           # Monte Carlo standard error
    confidence_intervals: Dict[str, Tuple[float, float]]  # 95% CI
    total_attribution: float               # Σ_i φ̂_i (should equal Δ)
    total_gap: float                       # Δ = F(x¹) - F(x⁰)
    reconciliation_error: float            # |total_attribution - Δ|
    evaluation_count: int
    per_walk_contributions: np.ndarray     # shape (B, k)


# ---------------------------------------------------------------------------
# Permutation SHAP Runner
# ---------------------------------------------------------------------------

class PermutationShapRunner:
    """
    Monte Carlo Permutation SHAP estimator.

    Parameters
    ----------
    engine : ForecastEngine
    builder : HybridBuilder
    players : list of str, optional
    """

    def __init__(
        self,
        engine: ForecastEngine,
        builder: HybridBuilder,
        players: List[str] | None = None,
    ) -> None:
        self.engine = engine
        self.builder = builder
        self.players = players or PLAYER_NAMES
        self.k = len(self.players)

        self.f0 = engine.evaluate(builder.x0)
        self.f1 = engine.evaluate(builder.x1)
        self.delta = self.f1 - self.f0

    # ------------------------------------------------------------------
    # Single walk evaluation
    # ------------------------------------------------------------------

    def _evaluate_walk(self, permutation: List[str]) -> np.ndarray:
        """
        Evaluate one sequential walk and return per-player contributions.

        Parameters
        ----------
        permutation : list of str

        Returns
        -------
        np.ndarray, shape (k,) ordered by self.players
        """
        player_to_idx = {p: i for i, p in enumerate(self.players)}
        contributions = np.zeros(self.k)

        prev_f = self.f0
        for j, player in enumerate(permutation):
            x_hybrid = self.builder.build_sequential(permutation, j + 1)
            curr_f = self.engine.evaluate(x_hybrid)
            contributions[player_to_idx[player]] = curr_f - prev_f
            prev_f = curr_f

        return contributions

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(
        self,
        n_samples: int = 100,
        seed: int = 42,
        paired: bool = True,
    ) -> PermShapResult:
        """
        Estimate Shapley values by averaging over randomly sampled permutations.

        Parameters
        ----------
        n_samples : int
            Number of permutations B to sample.  With paired=True, the actual
            number of unique permutations is ceil(n_samples/2)*2.
        seed : int
            RNG seed.
        paired : bool
            If True, include each sampled permutation together with its reverse
            to reduce Monte Carlo variance.

        Returns
        -------
        PermShapResult
        """
        rng = np.random.default_rng(seed)
        player_arr = np.array(self.players)
        all_contributions = []  # list of (k,) arrays

        n_draws = n_samples // 2 if paired else n_samples

        for _ in range(n_draws):
            perm_forward = list(rng.permutation(player_arr))
            contribs_f = self._evaluate_walk(perm_forward)
            all_contributions.append(contribs_f)

            if paired:
                perm_reverse = perm_forward[::-1]
                contribs_r = self._evaluate_walk(perm_reverse)
                all_contributions.append(contribs_r)

        # Pad to n_samples if needed
        while len(all_contributions) < n_samples:
            perm = list(rng.permutation(player_arr))
            all_contributions.append(self._evaluate_walk(perm))

        per_walk = np.stack(all_contributions[:n_samples], axis=0)  # (B, k)

        phi_arr = per_walk.mean(axis=0)
        se_arr = per_walk.std(axis=0, ddof=1) / np.sqrt(n_samples)

        # 95% confidence intervals (normal approximation)
        z = 1.96
        ci = {
            self.players[i]: (float(phi_arr[i] - z * se_arr[i]),
                               float(phi_arr[i] + z * se_arr[i]))
            for i in range(self.k)
        }

        total_attr = float(phi_arr.sum())

        return PermShapResult(
            n_samples=n_samples,
            seed=seed,
            attributions={self.players[i]: float(phi_arr[i]) for i in range(self.k)},
            std_errors={self.players[i]: float(se_arr[i]) for i in range(self.k)},
            confidence_intervals=ci,
            total_attribution=total_attr,
            total_gap=self.delta,
            reconciliation_error=abs(total_attr - self.delta),
            evaluation_count=n_samples * self.k,
            per_walk_contributions=per_walk,
        )

    # ------------------------------------------------------------------
    # Convergence study
    # ------------------------------------------------------------------

    def convergence_study(
        self,
        sample_sizes: List[int] | None = None,
        n_seeds: int = 5,
        paired: bool = True,
    ) -> pd.DataFrame:
        """
        Track convergence of φ̂ as n_samples increases.

        Returns
        -------
        pd.DataFrame with columns [n_samples, seed, player, attribution, std_error].
        """
        if sample_sizes is None:
            sample_sizes = [10, 20, 50, 100, 200, 500]

        records = []
        for n in sample_sizes:
            for seed in range(n_seeds):
                result = self.compute(n_samples=n, seed=seed, paired=paired)
                for player in self.players:
                    records.append({
                        "n_samples": n,
                        "seed": seed,
                        "player": player,
                        "attribution": result.attributions[player],
                        "std_error": result.std_errors[player],
                        "reconciliation_error": result.reconciliation_error,
                    })
        return pd.DataFrame(records)
