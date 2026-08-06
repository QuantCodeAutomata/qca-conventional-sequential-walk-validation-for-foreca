"""
Synthetic nonlinear forecast engine for CCAR/CECL attribution experiments.

The engine implements a quadratic polynomial with cross-term interactions,
making it:
  - Nonlinear      → sequential-walk order dependence is demonstrable
  - Differentiable → Integrated Gradients and Gradient SHAP are valid
  - Deterministic  → no simulation noise; no random-seed management needed
  - Black-box      → callers use evaluate(); gradients optionally via gradient()

Mathematical form
-----------------
  F(x) = c0
         + sum_i  a_i * x_i
         + sum_{i<j} b_ij * x_i * x_j
         + sum_i  d_i * x_i^2

where coefficients are fixed from a seeded RNG at construction time so that
every experiment uses an identical engine with reproducible results.
"""

from __future__ import annotations

import hashlib
import numpy as np
from typing import Dict, FrozenSet, List, Optional
from functools import lru_cache

from src.synthetic_data import ALL_FEATURES, ForecastRun, PLAYER_NAMES, PLAYER_FEATURES


class ForecastEngine:
    """
    Deterministic, differentiable nonlinear credit-loss forecast engine.

    Parameters
    ----------
    seed : int
        RNG seed for coefficient generation. Use the same seed across all
        experiments to ensure comparability.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._n = len(ALL_FEATURES)
        rng = np.random.default_rng(seed)

        # Scalar intercept
        self.c0: float = float(rng.uniform(0.05, 0.15))

        # Linear coefficients (a_i) – positively skewed toward loss drivers
        self.a: np.ndarray = rng.uniform(0.1, 1.0, size=self._n)

        # Quadratic (self-interaction) coefficients (d_i)
        self.d: np.ndarray = rng.uniform(-0.5, 0.5, size=self._n)

        # Pairwise cross-term coefficients (b_ij, i < j) stored as full matrix
        B_raw = rng.uniform(-0.8, 0.8, size=(self._n, self._n))
        self.B: np.ndarray = np.tril(B_raw) + np.tril(B_raw, -1).T
        np.fill_diagonal(self.B, 0.0)  # diagonal handled by d

        # Evaluation cache keyed by bytes hash of the input vector
        self._cache: Dict[bytes, float] = {}

        # Call-level diagnostics
        self._total_calls: int = 0
        self._cache_hits:  int = 0

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def evaluate(self, x: np.ndarray) -> float:
        """
        Evaluate the forecast function at input vector x.

        Parameters
        ----------
        x : np.ndarray, shape (n_features,)
            Input feature vector ordered by ALL_FEATURES.

        Returns
        -------
        float
            Scalar forecast value (projected credit loss fraction).
        """
        x = np.asarray(x, dtype=float)
        cache_key = x.tobytes()
        self._total_calls += 1
        if cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]

        linear = float(self.a @ x)
        quadratic = float(self.d @ (x ** 2))
        cross = float(0.5 * x @ self.B @ x)
        result = self.c0 + linear + quadratic + cross

        self._cache[cache_key] = result
        return result

    def evaluate_run(self, run: ForecastRun) -> float:
        """
        Evaluate the forecast engine on a ForecastRun object.

        Parameters
        ----------
        run : ForecastRun

        Returns
        -------
        float
        """
        return self.evaluate(run.as_vector())

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """
        Compute the analytic gradient ∂F/∂x at input vector x.

        For the quadratic form F(x):
          ∂F/∂x_i = a_i + 2*d_i*x_i + (B + B^T)_i · x / 2

        Since B is symmetric with zero diagonal, (B+B^T) = 2B:
          ∂F/∂x_i = a_i + 2*d_i*x_i + B_i · x

        Parameters
        ----------
        x : np.ndarray, shape (n_features,)

        Returns
        -------
        np.ndarray, shape (n_features,)
            Gradient vector.
        """
        x = np.asarray(x, dtype=float)
        return self.a + 2.0 * self.d * x + self.B @ x

    def cache_stats(self) -> Dict[str, int]:
        """Return call-level cache diagnostics."""
        return {
            "total_calls":  self._total_calls,
            "cache_hits":   self._cache_hits,
            "cache_misses": self._total_calls - self._cache_hits,
            "cache_size":   len(self._cache),
        }

    def reset_stats(self) -> None:
        """Reset call counters without clearing cached values."""
        self._total_calls = 0
        self._cache_hits  = 0

    def clear_cache(self) -> None:
        """Clear the evaluation cache and reset call counters."""
        self._cache.clear()
        self._total_calls = 0
        self._cache_hits  = 0


# ---------------------------------------------------------------------------
# Hybrid-state builder
# ---------------------------------------------------------------------------

class HybridBuilder:
    """
    Constructs hybrid input vectors by mixing run-0 and run-1 blocks.

    A hybrid state is defined by a coalition S ⊆ N (player set). For each
    feature that belongs to a player in S, the run-1 value is used; otherwise
    the run-0 value is used.

    Parameters
    ----------
    run0 : ForecastRun
        Baseline (run 0) archived forecast run.
    run1 : ForecastRun
        Target (run 1) archived forecast run.
    """

    def __init__(self, run0: ForecastRun, run1: ForecastRun) -> None:
        self.run0 = run0
        self.run1 = run1
        self.x0 = run0.as_vector()
        self.x1 = run1.as_vector()
        self._n = len(ALL_FEATURES)

        # Pre-compute feature indices for each player
        self._player_feature_idx: Dict[str, List[int]] = {
            player: [ALL_FEATURES.index(f) for f in feats]
            for player, feats in PLAYER_FEATURES.items()
        }

    def build(self, coalition: FrozenSet[str]) -> np.ndarray:
        """
        Build a hybrid input vector for a given coalition of players.

        Parameters
        ----------
        coalition : frozenset of str
            Set of player names whose inputs are taken from run 1;
            remaining players use run 0 inputs.

        Returns
        -------
        np.ndarray, shape (n_features,)
        """
        x = self.x0.copy()
        for player in coalition:
            for idx in self._player_feature_idx[player]:
                x[idx] = self.x1[idx]
        return x

    def build_sequential(
        self,
        permutation: List[str],
        step: int,
    ) -> np.ndarray:
        """
        Build the sequential hybrid state after step ``step`` of a walk.

        After step j, the first j players in the permutation are switched to
        run-1 values; the rest remain at run-0 values.

        Parameters
        ----------
        permutation : list of str
            Ordered list of player names defining the walk.
        step : int
            Number of players already switched (0 ≤ step ≤ len(permutation)).

        Returns
        -------
        np.ndarray, shape (n_features,)
        """
        switched = frozenset(permutation[:step])
        return self.build(switched)

    def interpolate(self, alpha: float) -> np.ndarray:
        """
        Return straight-line interpolation x(α) = x0 + α*(x1 - x0).

        Valid only for admissible continuous inputs.

        Parameters
        ----------
        alpha : float
            Interpolation parameter in [0, 1].

        Returns
        -------
        np.ndarray
        """
        return self.x0 + alpha * (self.x1 - self.x0)

    def delta(self) -> float:
        """Return x1 - x0 (input gap vector)."""
        return self.x1 - self.x0

    def player_feature_idx(self, player: str) -> List[int]:
        """Return feature indices for a given player block."""
        return self._player_feature_idx[player]
