"""
Owen Value (Hierarchical / Nested Shapley) for Forecast-Gap Attribution (Exp 3).

Implements the Owen (1977) value which respects a pre-specified partition G of
players into groups.  Attribution is computed by averaging player marginal
contributions over all group-level and within-group permutations:

  ψ_i = (1/m!) * (1/|G_g|!) * Σ_{σ ∈ Π_m} Σ_{τ ∈ Π_{G_g}}
         [v(P_σ^{g} ∪ T_τ^i) - v(P_σ^{g} ∪ T_τ^i \ {i})]

where P_σ^{g} = players from groups preceding g under σ,
      T_τ^i   = players in G_g preceding i under τ.

Equivalently, the Owen value equals the Shapley value of each player i computed
within the restricted game where i's within-group predecessors are fixed by the
group ordering, then averaged over group orderings.

Efficiency at player level:  Σ_i ψ_i = Δ
Group-level reconciliation:  Σ_{i ∈ G_g} ψ_i = Φ_g  and  Σ_g Φ_g = Δ

# Custom — Context7 found no library equivalent for Owen value in a hybrid
# credit forecast setting.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.exact_shapley import CoalitionCache
from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import PLAYER_NAMES, PLAYER_FEATURES


# ---------------------------------------------------------------------------
# Canonical hierarchy
# ---------------------------------------------------------------------------

#: Default top-level group → player mapping (one player per block here,
#: since each block IS the player in the coarse 5-player partition).
DEFAULT_GROUPS: Dict[str, List[str]] = {
    g: [g] for g in PLAYER_NAMES
}


# ---------------------------------------------------------------------------
# Owen Value Runner
# ---------------------------------------------------------------------------

class OwenValueRunner:
    """
    Computes Owen / hierarchical Shapley attributions for forecast-gap analysis.

    Parameters
    ----------
    engine : ForecastEngine
    builder : HybridBuilder
    groups : dict of {group_name: list of player names}
        Pre-specified partition of players into groups (fixed ex ante).
        Group names are the keys; values are lists of member player names.
    """

    def __init__(
        self,
        engine: ForecastEngine,
        builder: HybridBuilder,
        groups: Dict[str, List[str]] | None = None,
    ) -> None:
        self.engine = engine
        self.builder = builder

        self.groups = groups or DEFAULT_GROUPS
        self.group_names: List[str] = list(self.groups.keys())
        self.m = len(self.group_names)

        # Flat ordered player list derived from group ordering
        self.players: List[str] = [
            player
            for gname in self.group_names
            for player in self.groups[gname]
        ]
        self.k = len(self.players)

        self.f0: float = engine.evaluate(builder.x0)
        self.f1: float = engine.evaluate(builder.x1)
        self.delta: float = self.f1 - self.f0

        self.cache = CoalitionCache(engine, builder, self.players)

    # ------------------------------------------------------------------
    # Owen value by explicit permutation averaging
    # ------------------------------------------------------------------

    def compute_owen_value(self) -> Dict[str, float]:
        """
        Compute Owen values by averaging over all m! × Π_g(|G_g|!) orderings.

        For small m and small group sizes this is exact.  For larger settings,
        a Monte Carlo approximation is more practical (see permutation_shap.py
        for the general case).

        Returns
        -------
        dict : player → Owen value
        """
        accum: Dict[str, float] = {p: 0.0 for p in self.players}
        n_orderings = 0

        # Enumerate all group permutations
        for group_perm in itertools.permutations(self.group_names):
            # Enumerate all within-group member permutations
            within_group_perms = [
                list(itertools.permutations(self.groups[g]))
                for g in group_perm
            ]

            for within_combo in itertools.product(*within_group_perms):
                # Build the full player ordering
                full_order: List[str] = [
                    p
                    for g_members in within_combo
                    for p in g_members
                ]

                # Compute marginals along this ordering
                for j, player in enumerate(full_order):
                    coalition_before = frozenset(full_order[:j])
                    coalition_after = frozenset(full_order[:j + 1])
                    accum[player] += (
                        self.cache.v(coalition_after)
                        - self.cache.v(coalition_before)
                    )
                n_orderings += 1

        psi: Dict[str, float] = {
            p: accum[p] / n_orderings for p in self.players
        }
        return psi

    # ------------------------------------------------------------------
    # Group-level aggregation
    # ------------------------------------------------------------------

    def group_attributions(self, psi: Dict[str, float]) -> Dict[str, float]:
        """
        Aggregate player attributions to group level.

        Φ_g = Σ_{i ∈ G_g} ψ_i

        Parameters
        ----------
        psi : dict (player → Owen value)

        Returns
        -------
        dict : group_name → group attribution Φ_g
        """
        return {
            gname: sum(psi[p] for p in members)
            for gname, members in self.groups.items()
        }

    # ------------------------------------------------------------------
    # Verification helpers
    # ------------------------------------------------------------------

    def verify_player_efficiency(self, psi: Dict[str, float]) -> float:
        """
        |Σ_i ψ_i - Δ|
        """
        return abs(sum(psi.values()) - self.delta)

    def verify_group_reconciliation(
        self,
        psi: Dict[str, float],
        phi_g: Dict[str, float],
    ) -> pd.DataFrame:
        """
        Verify that child attributions sum to group attributions.

        Returns a DataFrame with group, group_sum, computed_phi_g, error.
        """
        records = []
        for gname, members in self.groups.items():
            group_sum = sum(psi[p] for p in members)
            error = abs(group_sum - phi_g[gname])
            records.append({
                "group": gname,
                "members": members,
                "child_sum": group_sum,
                "group_phi": phi_g[gname],
                "error": error,
            })
        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> Tuple[Dict[str, float], Dict[str, float], pd.DataFrame]:
        """
        Run Owen value computation and return diagnostics.

        Returns
        -------
        psi : dict (player → Owen value)
        phi_g : dict (group → group attribution)
        reconciliation_df : DataFrame of group reconciliation checks
        """
        psi = self.compute_owen_value()
        phi_g = self.group_attributions(psi)
        recon_df = self.verify_group_reconciliation(psi, phi_g)
        return psi, phi_g, recon_df
