"""
Conventional Sequential Walk for Forecast-Gap Attribution (Experiment 1).

The sequential walk exactly decomposes the total forecast gap Δ = F(x¹) - F(x⁰)
into per-player step contributions along a chosen input-replacement order
(permutation π).  The decomposition telescopes exactly by construction:

    Σ_j  C_{π_j}^π = Δ

but attributions generally differ across permutations when F is nonlinear.

Reference: Paper Section on Conventional Sequential Walk.
"""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import ForecastRun, PLAYER_NAMES


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class WalkResult:
    """Results from one sequential-walk traversal."""

    permutation: List[str]
    step_forecasts: List[float]         # F(x^{π,j}) for j = 0, …, k
    step_contributions: Dict[str, float] # player → C_{π_j}^π
    total_gap: float                     # Δ = F(x¹) - F(x⁰)
    reconciliation_error: float          # |Σ contributions - Δ|
    cache_hits: int = 0


# ---------------------------------------------------------------------------
# Sequential Walk Runner
# ---------------------------------------------------------------------------

class SequentialWalkRunner:
    """
    Executes conventional sequential walks over a run pair.

    Parameters
    ----------
    engine : ForecastEngine
        Shared forecast engine (carries evaluation cache).
    builder : HybridBuilder
        Hybrid-state constructor for the run pair.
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

        # Precompute endpoints
        self.f0: float = engine.evaluate(builder.x0)
        self.f1: float = engine.evaluate(builder.x1)
        self.delta: float = self.f1 - self.f0

    # ------------------------------------------------------------------
    # Single walk
    # ------------------------------------------------------------------

    def run_walk(self, permutation: List[str]) -> WalkResult:
        """
        Execute one sequential walk for the given permutation.

        Parameters
        ----------
        permutation : list of str
            Ordered list of all players defining replacement sequence.

        Returns
        -------
        WalkResult
        """
        assert set(permutation) == set(self.players), (
            "permutation must cover exactly the player set"
        )
        k = len(permutation)
        cache_before = len(self.engine._cache)

        # Evaluate F on each sequential hybrid state (step 0 … k)
        step_forecasts: List[float] = []
        for step in range(k + 1):
            x_hybrid = self.builder.build_sequential(permutation, step)
            step_forecasts.append(self.engine.evaluate(x_hybrid))

        cache_hits = len(self.engine._cache) - cache_before

        # Compute per-player step contributions
        contributions: Dict[str, float] = {}
        for j, player in enumerate(permutation):
            contributions[player] = step_forecasts[j + 1] - step_forecasts[j]

        total_contribution = sum(contributions.values())
        # total_gap = actual gap traversed by this walk (F[final hybrid] - F[x⁰]);
        # equals self.delta when all players are included in permutation
        walk_gap = step_forecasts[-1] - step_forecasts[0]
        reconciliation_error = abs(total_contribution - walk_gap)

        return WalkResult(
            permutation=permutation,
            step_forecasts=step_forecasts,
            step_contributions=contributions,
            total_gap=walk_gap,
            reconciliation_error=reconciliation_error,
            cache_hits=cache_hits,
        )

    # ------------------------------------------------------------------
    # Multiple walks / order sensitivity
    # ------------------------------------------------------------------

    def run_multiple_walks(
        self,
        permutations: List[List[str]] | None = None,
        max_orders: int | None = None,
        n_orders: int | None = None,
        seed: int | None = None,
    ) -> List[WalkResult]:
        """
        Run sequential walks over multiple permutations.

        Parameters
        ----------
        permutations : list of permutations, optional
            Explicit list of orderings.  If None, orderings are generated
            automatically.
        max_orders : int, optional
            When no explicit permutations are given, take the first
            ``max_orders`` entries from the lexicographic enumeration.
        n_orders : int, optional
            When given, draw ``n_orders`` permutations uniformly at random
            using ``seed`` for reproducibility (takes priority over
            ``max_orders``).
        seed : int, optional
            Random seed used when ``n_orders`` is specified.

        Returns
        -------
        list of WalkResult
        """
        if permutations is not None:
            return [self.run_walk(perm) for perm in permutations]

        all_perms = list(itertools.permutations(self.players))

        if n_orders is not None:
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(all_perms), size=n_orders, replace=False)
            selected = [list(all_perms[i]) for i in indices]
        elif max_orders is not None:
            selected = [list(p) for p in all_perms[:max_orders]]
        else:
            selected = [list(p) for p in all_perms]

        return [self.run_walk(perm) for perm in selected]

    # ------------------------------------------------------------------
    # Dispersion summary
    # ------------------------------------------------------------------

    @staticmethod
    def order_sensitivity_summary(results: List[WalkResult]) -> pd.DataFrame:
        """
        Summarise player-attribution dispersion across walk orders.

        Parameters
        ----------
        results : list of WalkResult

        Returns
        -------
        pd.DataFrame
            Index = player names; columns = mean, std, min, max, range.
        """
        players = list(results[0].step_contributions.keys())
        data = {
            player: [r.step_contributions[player] for r in results]
            for player in players
        }
        df = pd.DataFrame(data)
        summary = pd.DataFrame({
            "mean": df.mean(),
            "std": df.std(),
            "min": df.min(),
            "max": df.max(),
            "range": df.max() - df.min(),
        })
        return summary

    def contributions_dataframe(self, results: List[WalkResult]) -> pd.DataFrame:
        """
        Return a DataFrame of per-walk, per-player contributions.

        Rows indexed by permutation order string; columns = player names.
        """
        records = []
        index_labels = []
        for r in results:
            records.append(r.step_contributions)
            index_labels.append(str(r.permutation))
        df = pd.DataFrame(records, index=index_labels)
        return df[self.players]  # ensure consistent column order
