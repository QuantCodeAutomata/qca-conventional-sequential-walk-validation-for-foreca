"""
Kernel SHAP Approximation for Forecast-Gap Attribution (Exp 7).

Kernel SHAP (Lundberg & Lee, 2017) approximates Shapley values via a
weighted least-squares (WLS) regression over coalition indicator vectors:

  g(z^S) = Σ_i φ_i z_i^S   (or + φ_0 intercept)

with Shapley kernel weights:
  π_SHAP(S) = (k-1) / [C(k,|S|) * |S| * (k-|S|)]

and the efficiency constraint Σ_i φ_i = Δ enforced explicitly.

When all 2^k coalitions are used without regularisation, the WLS solution
reproduces exact Shapley values.

# Custom — Context7: shap.KernelExplainer requires a model callable that
# accepts masked input arrays; here we use custom coalition-hybrid evaluation
# and scipy WLS to maintain full audit control over the forecast engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.exact_shapley import CoalitionCache
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import PLAYER_NAMES


# ---------------------------------------------------------------------------
# Shapley kernel weight
# ---------------------------------------------------------------------------

def shapley_kernel_weight(k: int, s: int) -> float:
    """
    Compute the Shapley kernel weight π_SHAP(S) for a coalition of size s.

    π_SHAP(S) = (k-1) / [C(k,s) * s * (k-s)]

    Edge cases |S|=0 and |S|=k are excluded from the WLS (infinite weight
    interpreted as hard constraints handled via the efficiency constraint).

    Parameters
    ----------
    k : int
        Total number of players.
    s : int
        Coalition size |S|.
    """
    if s == 0 or s == k:
        return 0.0  # excluded from WLS; handled via constraints
    return (k - 1) / (comb(k, s) * s * (k - s))


# ---------------------------------------------------------------------------
# Coalition sampler
# ---------------------------------------------------------------------------

class CoalitionSampler:
    """
    Samples coalitions with optional complementary-pair inclusion.

    Parameters
    ----------
    players : list of str
    seed : int
    """

    def __init__(self, players: List[str], seed: int = 42) -> None:
        self.players = players
        self.k = len(players)
        self.rng = np.random.default_rng(seed)

    def sample(
        self,
        n_coalitions: int,
        complementary_pairs: bool = True,
    ) -> List[FrozenSet[str]]:
        """
        Sample n_coalitions coalitions (excluding ∅ and N).

        Parameters
        ----------
        n_coalitions : int
            Number of coalitions to return (including complements if paired).
        complementary_pairs : bool
            If True, for each sampled S also include N\\S (complement).

        Returns
        -------
        list of frozensets (unique)
        """
        full = frozenset(self.players)
        seen: set = set()
        result: List[FrozenSet[str]] = []

        target = n_coalitions
        max_attempts = n_coalitions * 20

        attempts = 0
        while len(result) < target and attempts < max_attempts:
            size = int(self.rng.integers(1, self.k))  # 1 … k-1
            subset = frozenset(
                self.rng.choice(self.players, size=size, replace=False).tolist()
            )
            attempts += 1

            if subset not in seen and subset != full:
                seen.add(subset)
                result.append(subset)

            if complementary_pairs:
                complement = full - subset
                if (complement not in seen and len(complement) > 0
                        and complement != full):
                    seen.add(complement)
                    result.append(complement)

        return result

    def all_coalitions(self) -> List[FrozenSet[str]]:
        """Return all 2^k - 2 proper non-empty coalitions."""
        import itertools
        result = []
        for size in range(1, self.k):
            for combo in itertools.combinations(self.players, size):
                result.append(frozenset(combo))
        return result


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class KernelShapResult:
    """Results from one Kernel SHAP fit."""

    n_coalitions_used: int
    seed: int
    attributions: Dict[str, float]
    total_attribution: float
    total_gap: float
    reconciliation_error: float
    wls_residuals: np.ndarray
    r_squared: float


# ---------------------------------------------------------------------------
# Kernel SHAP Fitter
# ---------------------------------------------------------------------------

class KernelShapFitter:
    """
    Fits Kernel SHAP attributions via efficiency-constrained WLS.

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

        self.coalition_cache = CoalitionCache(engine, builder, self.players)

    # ------------------------------------------------------------------
    # WLS solver with efficiency constraint
    # ------------------------------------------------------------------

    def _fit_wls(
        self,
        coalitions: List[FrozenSet[str]],
    ) -> Dict[str, float]:
        """
        Solve the efficiency-constrained WLS:

          min_φ  Σ_S π(S) [v(S) - Σ_i φ_i z_i^S]²
          s.t.   Σ_i φ_i = Δ

        The constraint is enforced by eliminating the last coefficient:
          φ_k = Δ - Σ_{i<k} φ_i

        Parameters
        ----------
        coalitions : list of frozenset

        Returns
        -------
        dict : player → Kernel SHAP estimate
        """
        m = len(coalitions)
        player_idx = {p: i for i, p in enumerate(self.players)}

        # Build design matrix Z (m × k), weight vector w, response y
        Z = np.zeros((m, self.k))
        w = np.zeros(m)
        y = np.zeros(m)

        for row, S in enumerate(coalitions):
            s = len(S)
            w[row] = shapley_kernel_weight(self.k, s)
            y[row] = self.coalition_cache.v(S)
            for p in S:
                Z[row, player_idx[p]] = 1.0

        # Eliminate last column to enforce Σ φ_i = Δ
        # Z_reduced φ_1:k-1 = y - z_k * Δ_effective
        z_last = Z[:, -1]
        y_adj = y - z_last * self.delta
        Z_red = Z[:, :-1] - np.outer(z_last, np.ones(self.k - 1))

        # Weighted least squares: (Z_red^T W Z_red) φ_red = Z_red^T W y_adj
        W = np.diag(w)
        ZtW = Z_red.T @ W
        try:
            phi_red = np.linalg.lstsq(ZtW @ Z_red, ZtW @ y_adj, rcond=None)[0]
        except np.linalg.LinAlgError:
            phi_red = np.zeros(self.k - 1)

        phi_last = self.delta - phi_red.sum()
        phi_arr = np.append(phi_red, phi_last)

        return {self.players[i]: float(phi_arr[i]) for i in range(self.k)}

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(
        self,
        n_coalitions: int = 60,
        seed: int = 42,
        complementary_pairs: bool = True,
        use_all_coalitions: bool = False,
    ) -> KernelShapResult:
        """
        Estimate Kernel SHAP attributions.

        Parameters
        ----------
        n_coalitions : int
            Number of sampled coalitions.
        seed : int
            RNG seed for coalition sampling.
        complementary_pairs : bool
            Include complementary pairs for stability.
        use_all_coalitions : bool
            If True, use all 2^k - 2 coalitions (exact Shapley result).

        Returns
        -------
        KernelShapResult
        """
        sampler = CoalitionSampler(self.players, seed=seed)

        if use_all_coalitions:
            coalitions = sampler.all_coalitions()
        else:
            coalitions = sampler.sample(
                n_coalitions, complementary_pairs=complementary_pairs
            )

        phi = self._fit_wls(coalitions)
        total_attr = sum(phi.values())
        reconciliation_error = abs(total_attr - self.delta)

        # Compute WLS residuals for diagnostics
        player_idx = {p: i for i, p in enumerate(self.players)}
        phi_arr = np.array([phi[p] for p in self.players])
        residuals = []
        y_all = []
        y_hat_all = []
        for S in coalitions:
            z = np.zeros(self.k)
            for p in S:
                z[player_idx[p]] = 1.0
            v_s = self.coalition_cache.v(S)
            v_hat = float(z @ phi_arr)
            residuals.append(v_s - v_hat)
            y_all.append(v_s)
            y_hat_all.append(v_hat)

        residuals_arr = np.array(residuals)
        y_all_arr = np.array(y_all)
        ss_res = np.sum(residuals_arr ** 2)
        ss_tot = np.sum((y_all_arr - y_all_arr.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

        return KernelShapResult(
            n_coalitions_used=len(coalitions),
            seed=seed,
            attributions=phi,
            total_attribution=total_attr,
            total_gap=self.delta,
            reconciliation_error=reconciliation_error,
            wls_residuals=residuals_arr,
            r_squared=r2,
        )

    # ------------------------------------------------------------------
    # Stability study
    # ------------------------------------------------------------------

    def stability_study(
        self,
        coalition_sizes: List[int] | None = None,
        n_seeds: int = 5,
    ) -> pd.DataFrame:
        """
        Study estimate stability across coalition sampling sizes and seeds.

        Returns
        -------
        pd.DataFrame with columns [n_coalitions, seed, player, attribution, r2].
        """
        if coalition_sizes is None:
            coalition_sizes = [10, 20, 40, 80, 160]

        records = []
        for nc in coalition_sizes:
            for seed in range(n_seeds):
                result = self.compute(n_coalitions=nc, seed=seed)
                for player in self.players:
                    records.append({
                        "n_coalitions": result.n_coalitions_used,
                        "seed": seed,
                        "player": player,
                        "attribution": result.attributions[player],
                        "r_squared": result.r_squared,
                        "reconciliation_error": result.reconciliation_error,
                    })
        return pd.DataFrame(records)
