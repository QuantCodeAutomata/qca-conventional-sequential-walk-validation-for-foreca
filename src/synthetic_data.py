"""
Synthetic archived forecast-run data generator for CCAR/CECL-style attribution experiments.

Simulates two archived forecast runs with the five standard player blocks:
  1. launch_point  – loan/account portfolio snapshot attributes
  2. macro         – macroeconomic scenario paths (UER, GDP, HPI, rates, CRE)
  3. model_suite   – PD, LGD, EAD model parameters
  4. biz_assumptions – originations, utilization, growth
  5. overlays      – management expert adjustments

Each block contributes sub-features; the scalar forecast target is total projected
credit loss expressed as a fraction of portfolio balance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Player / block definitions
# ---------------------------------------------------------------------------

#: Ordered list of top-level player names (also the canonical player ordering).
PLAYER_NAMES: List[str] = [
    "launch_point",
    "macro",
    "model_suite",
    "biz_assumptions",
    "overlays",
]

#: Sub-features that belong to each top-level player block.
PLAYER_FEATURES: Dict[str, List[str]] = {
    "launch_point": ["balance_avg", "wtd_avg_rating", "collateral_ratio"],
    "macro": ["uer_peak", "gdp_trough", "hpi_change", "rate_shock"],
    "model_suite": ["pd_intercept", "lgd_severity", "ead_utilization"],
    "biz_assumptions": ["origination_growth", "repayment_rate"],
    "overlays": ["expert_adj_pd", "expert_adj_lgd"],
}

#: Flat ordered list of all feature names.
ALL_FEATURES: List[str] = [
    feat for player in PLAYER_NAMES for feat in PLAYER_FEATURES[player]
]

#: Map from feature name → player name.
FEATURE_TO_PLAYER: Dict[str, str] = {
    feat: player
    for player, feats in PLAYER_FEATURES.items()
    for feat in feats
}


# ---------------------------------------------------------------------------
# Archived run snapshot
# ---------------------------------------------------------------------------

@dataclass
class ForecastRun:
    """Frozen snapshot of one archived CCAR/CECL forecast run."""

    run_id: str
    inputs: Dict[str, float]   # feature_name → value
    forecast: float = 0.0      # scalar output (total projected loss fraction)

    def as_vector(self) -> np.ndarray:
        """Return inputs as a numpy array ordered by ALL_FEATURES."""
        return np.array([self.inputs[f] for f in ALL_FEATURES], dtype=float)

    def as_series(self) -> pd.Series:
        """Return inputs as a pandas Series."""
        return pd.Series(self.inputs, name=self.run_id)[ALL_FEATURES]


# ---------------------------------------------------------------------------
# Default run-pair factory (deterministic via seed)
# ---------------------------------------------------------------------------

def make_run_pair(
    seed: int = 42,
    shift_scale: float = 0.25,
) -> Tuple[ForecastRun, ForecastRun]:
    """
    Generate a reproducible pair of synthetic archived forecast runs.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    shift_scale : float
        Magnitude of changes between run 0 and run 1 for each feature.

    Returns
    -------
    run0, run1 : ForecastRun
        Two frozen forecast-run snapshots.
    """
    rng = np.random.default_rng(seed)

    # Run-0 baseline values (centred near realistic fractions / small numbers)
    baseline: Dict[str, float] = {
        "balance_avg": 0.50,
        "wtd_avg_rating": 0.60,
        "collateral_ratio": 0.45,
        "uer_peak": 0.08,
        "gdp_trough": -0.03,
        "hpi_change": -0.10,
        "rate_shock": 0.02,
        "pd_intercept": 0.05,
        "lgd_severity": 0.40,
        "ead_utilization": 0.65,
        "origination_growth": 0.03,
        "repayment_rate": 0.12,
        "expert_adj_pd": 0.01,
        "expert_adj_lgd": 0.02,
    }

    # Run-1 shifts each feature by a deterministic random amount
    shifts: Dict[str, float] = {
        feat: rng.uniform(-shift_scale, shift_scale) * abs(val)
        for feat, val in baseline.items()
    }

    run0_inputs = {feat: float(val) for feat, val in baseline.items()}
    run1_inputs = {feat: float(val) + shifts[feat] for feat, val in baseline.items()}

    run0 = ForecastRun(run_id="run_0", inputs=run0_inputs)
    run1 = ForecastRun(run_id="run_1", inputs=run1_inputs)

    return run0, run1


def make_multiple_run_pairs(
    n_pairs: int = 3,
    seeds: List[int] | None = None,
) -> List[Tuple[ForecastRun, ForecastRun]]:
    """
    Generate multiple reproducible run pairs for cross-pair benchmarking.

    Parameters
    ----------
    n_pairs : int
        Number of run pairs to generate.
    seeds : list of int, optional
        Seeds for each pair; defaults to [42, 43, …].

    Returns
    -------
    list of (run0, run1) tuples
    """
    if seeds is None:
        seeds = list(range(42, 42 + n_pairs))
    return [make_run_pair(seed=s) for s in seeds[:n_pairs]]
