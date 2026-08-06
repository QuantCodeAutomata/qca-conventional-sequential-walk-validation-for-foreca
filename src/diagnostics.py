"""
Diagnostics collector and comparison utilities for exp_8 cross-method benchmarking.

Aggregates per-method results into a unified comparison table and generates
an admissibility map for each combination of system characteristics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Admissibility map
# ---------------------------------------------------------------------------

ADMISSIBILITY_MAP: Dict[str, Dict[str, bool]] = {
    "sequential_walk": {
        "black_box": True,
        "grouped_players": True,
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,  # fails on invalid hybrids
        "exact_reconciliation": True,
        "order_independent": False,
    },
    "exact_shapley": {
        "black_box": True,
        "grouped_players": True,
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,
        "order_independent": True,
    },
    "hierarchical_shapley": {
        "black_box": True,
        "grouped_players": True,    # requires pre-specified groups
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,
        "order_independent": True,
    },
    "permutation_shap": {
        "black_box": True,
        "grouped_players": True,
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,   # sample-average exact
        "order_independent": True,
    },
    "kernel_shap": {
        "black_box": True,
        "grouped_players": True,
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,   # when all coalitions used
        "order_independent": True,
    },
    "integrated_gradients": {
        "black_box": False,             # requires gradients
        "grouped_players": False,       # feature-level only
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,   # approximate; residual → 0
        "order_independent": False,     # path dependent
    },
    "gradient_shap": {
        "black_box": False,             # requires gradients
        "grouped_players": False,
        "continuous_differentiable": True,
        "invalid_hybrids_ok": False,
        "exact_reconciliation": True,   # up to MC error
        "order_independent": True,
    },
}


# ---------------------------------------------------------------------------
# DiagnosticsCollector
# ---------------------------------------------------------------------------

class DiagnosticsCollector:
    """
    Collects per-method attribution results and computes comparison diagnostics.
    """

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

    def add(
        self,
        method: str,
        attributions: Dict[str, float],
        delta: float,
        total_gap: float,
        runtime_s: float = 0.0,
        n_evaluations: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add one method's attribution result.

        Parameters
        ----------
        method : str
            Method name.
        attributions : dict player → attribution value
        delta : float
            F(x¹) - F(x⁰) total gap.
        total_gap : float
            Sum of attributions (should equal delta for efficient methods).
        runtime_s : float
            Wall-clock runtime in seconds.
        n_evaluations : int
            Number of forecast engine evaluations (or gradient evaluations).
        extra : dict, optional
            Additional diagnostics (e.g. std_error, r_squared).
        """
        record = {
            "method": method,
            "attributions": attributions,
            "delta": delta,
            "total_attribution": total_gap,
            "reconciliation_error": abs(total_gap - delta),
            "runtime_s": runtime_s,
            "n_evaluations": n_evaluations,
        }
        if extra:
            record.update(extra)
        self._records.append(record)

    def attribution_comparison_table(self) -> pd.DataFrame:
        """
        Return a wide-format table of attributions by method.

        Rows = players; columns = methods.
        """
        if not self._records:
            return pd.DataFrame()

        all_players = list(self._records[0]["attributions"].keys())
        data = {}
        for rec in self._records:
            data[rec["method"]] = pd.Series(rec["attributions"])

        df = pd.DataFrame(data)
        df.index.name = "player"
        return df

    def summary_table(self) -> pd.DataFrame:
        """
        Return a summary table with reconciliation errors and costs.
        """
        rows = []
        for rec in self._records:
            row = {
                "method": rec["method"],
                "total_attribution": rec["total_attribution"],
                "delta": rec["delta"],
                "reconciliation_error": rec["reconciliation_error"],
                "runtime_s": rec["runtime_s"],
                "n_evaluations": rec["n_evaluations"],
            }
            for k in ["std_error_mean", "r_squared", "completeness_residual",
                      "n_samples", "n_coalitions"]:
                row[k] = rec.get(k, np.nan)
            rows.append(row)
        return pd.DataFrame(rows).set_index("method")

    def admissibility_table(self) -> pd.DataFrame:
        """Return the static admissibility map as a DataFrame."""
        return pd.DataFrame(ADMISSIBILITY_MAP).T

    def records(self) -> List[Dict[str, Any]]:
        """Return raw records list."""
        return self._records
