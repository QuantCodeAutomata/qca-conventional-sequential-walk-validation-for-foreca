"""
Exact Shapley Value Attribution for Forecast-Gap Analysis (Experiment 2).

Computes exact Shapley values using two equivalent formulations:

Coalition form (Shapley 1953):
    φ_i = Σ_{S ⊆ N\{i}}  [|S|!(k-|S|-1)!/k!] * [v(S∪{i}) - v(S)]

Permutation-average form (Shapley 1953):
    φ_i = (1/k!) Σ_{π ∈ Π_k}  [F(x^{π,j}) - F(x^{π,j-1})]

where v(S) = F(x^S) - F(x^∅).

Both forms are verified to give identical results up to machine precision.
Efficiency: Σ_i φ_i = Δ = F(x¹) - F(x⁰) always holds exactly.

# Custom — Context7 found no library equivalent for archived hybrid-run
# coalition valuation in a credit forecast setting.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import comb as sp_comb

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import PLAYER_NAMES


# ---------------------------------------------------------------------------
# Coalition cache
# ---------------------------------------------------------------------------

class CoalitionCache:
    """
    Lazy cache of coalition forecast values v(S) = F(x^S) - F(x^∅).

    Parameters
    ----------
    engine : ForecastEngine
    builder : HybridBuilder
    players : list of str
    """

    def __init__(
        self,
        engine: ForecastEngine,
        builder: HybridBuilder,
        players: List[str],
    ) -> None:
        self.engine = engine
        self.builder = builder
        self.players = players
        self._raw: Dict[FrozenSet[str], float] = {}
        self.f_empty: float = engine.evaluate(builder.x0)  # v(∅) baseline = F(x⁰)

    def raw_forecast(self, coalition: FrozenSet[str]) -> float:
        """Return F(x^S) (raw forecast, cached)."""
        if coalition not in self._raw:
            x = self.builder.build(coalition)
            self._raw[coalition] = self.engine.evaluate(x)
        return self._raw[coalition]

    def v(self, coalition: FrozenSet[str]) -> float:
        """Return coalition value v(S) = F(x^S) - F(x^∅)."""
        return self.raw_forecast(coalition) - self.f_empty

    def precompute_all(self) -> int:
        """
        Precompute F for all 2^k coalitions.

        Returns
        -------
        int
            Number of distinct evaluations performed.
        """
        count = 0
        for size in range(len(self.players) + 1):
            for subset in itertools.combinations(self.players, size):
                s = frozenset(subset)
                if s not in self._raw:
                    self.raw_forecast(s)
                    count += 1
        return count

    def evaluation_count(self) -> int:
        """Return total number of distinct coalition evaluations."""
        return len(self._raw)


# ---------------------------------------------------------------------------
# Exact Shapley computation
# ---------------------------------------------------------------------------

class ExactShapleyRunner:
    """
    Computes exact Shapley values for forecast-gap attribution.

    Parameters
    ----------
    engine : ForecastEngine
    builder : HybridBuilder
    players : list of str, optional
        Player set N.  Defaults to PLAYER_NAMES.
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

        self.f0: float = engine.evaluate(builder.x0)
        self.f1: float = engine.evaluate(builder.x1)
        self.delta: float = self.f1 - self.f0

        self.cache = CoalitionCache(engine, builder, self.players)

    # ------------------------------------------------------------------
    # Coalition-form Shapley
    # ------------------------------------------------------------------

    def compute_coalition_form(self) -> Dict[str, float]:
        """
        Compute exact Shapley values using the coalition formula.

        φ_i = Σ_{S ⊆ N\{i}} [|S|!(k-|S|-1)!/k!] * [v(S∪{i}) - v(S)]

        Returns
        -------
        dict : player → Shapley value
        """
        k = self.k
        phi: Dict[str, float] = {p: 0.0 for p in self.players}

        for i, player in enumerate(self.players):
            others = [p for p in self.players if p != player]
            for size in range(k):  # |S| = 0, …, k-1
                weight = (math.factorial(size) * math.factorial(k - size - 1)
                          / math.factorial(k))
                for subset in itertools.combinations(others, size):
                    S = frozenset(subset)
                    S_union_i = S | {player}
                    marginal = self.cache.v(S_union_i) - self.cache.v(S)
                    phi[player] += weight * marginal

        return phi

    # ------------------------------------------------------------------
    # Permutation-average Shapley
    # ------------------------------------------------------------------

    def compute_permutation_average(self) -> Dict[str, float]:
        """
        Compute exact Shapley values by averaging over all k! permutations.

        Returns
        -------
        dict : player → Shapley value
        """
        k = self.k
        accum: Dict[str, float] = {p: 0.0 for p in self.players}
        n_perms = 0

        for perm in itertools.permutations(self.players):
            perm_list = list(perm)
            for j, player in enumerate(perm_list):
                coalition_before = frozenset(perm_list[:j])
                coalition_after = frozenset(perm_list[:j + 1])
                accum[player] += (
                    self.cache.v(coalition_after) - self.cache.v(coalition_before)
                )
            n_perms += 1

        phi = {p: accum[p] / n_perms for p in self.players}
        return phi

    # ------------------------------------------------------------------
    # Efficiency verification
    # ------------------------------------------------------------------

    def verify_efficiency(self, phi: Dict[str, float]) -> float:
        """
        Check efficiency: |Σ_i φ_i - Δ|.

        Parameters
        ----------
        phi : dict

        Returns
        -------
        float : absolute efficiency error
        """
        return abs(sum(phi.values()) - self.delta)

    # ------------------------------------------------------------------
    # Run and report
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """
        Compute Shapley values using both formulations and return comparison.

        Returns
        -------
        pd.DataFrame
            Columns: coalition_form, permutation_avg, difference.
        """
        phi_coal = self.compute_coalition_form()
        phi_perm = self.compute_permutation_average()

        df = pd.DataFrame({
            "coalition_form": pd.Series(phi_coal),
            "permutation_avg": pd.Series(phi_perm),
        })
        df["difference"] = (df["coalition_form"] - df["permutation_avg"]).abs()
        df.index.name = "player"
        return df

    def efficiency_error(self, phi: Dict[str, float]) -> float:
        """Alias for verify_efficiency."""
        return self.verify_efficiency(phi)
