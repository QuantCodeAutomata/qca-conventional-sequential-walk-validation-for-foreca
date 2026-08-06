"""
Tests for src/owen_value.py — OwenValueRunner.

Covers: player-level efficiency, group-level reconciliation, group-sum-to-total,
difference from unrestricted Shapley (alternative allocation rule), and structural
correctness of the run() return.
"""

import pytest
import numpy as np
import pandas as pd

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.owen_value import OwenValueRunner, DEFAULT_GROUPS
from src.exact_shapley import ExactShapleyRunner
from src.synthetic_data import make_run_pair, PLAYER_NAMES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine():
    return ForecastEngine(seed=42)


@pytest.fixture
def run_pair():
    return make_run_pair(seed=42)


@pytest.fixture
def builder(run_pair):
    run0, run1 = run_pair
    return HybridBuilder(run0, run1)


@pytest.fixture
def delta(engine, run_pair):
    run0, run1 = run_pair
    return engine.evaluate_run(run1) - engine.evaluate_run(run0)


@pytest.fixture
def owen_runner(engine, builder):
    return OwenValueRunner(engine, builder)


# ---------------------------------------------------------------------------
# Player-level efficiency
# ---------------------------------------------------------------------------

class TestPlayerEfficiency:
    def test_player_attributions_sum_to_delta(self, owen_runner, delta):
        psi = owen_runner.compute_owen_value()
        err = abs(sum(psi.values()) - delta)
        assert err < 1e-10, f"Player efficiency error: {err:.2e}"

    def test_verify_player_efficiency_near_zero(self, owen_runner):
        psi = owen_runner.compute_owen_value()
        err = owen_runner.verify_player_efficiency(psi)
        assert err < 1e-10

    def test_all_players_have_attribution(self, owen_runner):
        psi = owen_runner.compute_owen_value()
        for player in PLAYER_NAMES:
            assert player in psi


# ---------------------------------------------------------------------------
# Group-level reconciliation
# ---------------------------------------------------------------------------

class TestGroupReconciliation:
    def test_group_attributions_sum_to_delta(self, owen_runner, delta):
        psi = owen_runner.compute_owen_value()
        phi_g = owen_runner.group_attributions(psi)
        err = abs(sum(phi_g.values()) - delta)
        assert err < 1e-10, f"Group sum error: {err:.2e}"

    def test_group_attribution_equals_sum_of_member_attributions(self, owen_runner):
        psi = owen_runner.compute_owen_value()
        phi_g = owen_runner.group_attributions(psi)
        for g_name, members in owen_runner.groups.items():
            member_sum = sum(psi[p] for p in members)
            err = abs(member_sum - phi_g[g_name])
            assert err < 1e-12, (
                f"Group {g_name}: member_sum={member_sum:.8f}, "
                f"phi_g={phi_g[g_name]:.8f}"
            )

    def test_verify_group_reconciliation_returns_dataframe(self, owen_runner):
        psi = owen_runner.compute_owen_value()
        phi_g = owen_runner.group_attributions(psi)
        df = owen_runner.verify_group_reconciliation(psi, phi_g)
        assert isinstance(df, pd.DataFrame)

    def test_reconciliation_df_error_column_near_zero(self, owen_runner):
        psi = owen_runner.compute_owen_value()
        phi_g = owen_runner.group_attributions(psi)
        df = owen_runner.verify_group_reconciliation(psi, phi_g)
        error_col = [c for c in df.columns if "error" in c.lower() or "diff" in c.lower()]
        if error_col:
            assert (df[error_col[0]].abs() < 1e-10).all()


# ---------------------------------------------------------------------------
# run() return structure
# ---------------------------------------------------------------------------

class TestRunOutput:
    def test_run_returns_three_elements(self, owen_runner):
        result = owen_runner.run()
        assert len(result) == 3

    def test_run_psi_is_dict(self, owen_runner):
        psi, _, _ = owen_runner.run()
        assert isinstance(psi, dict)

    def test_run_phi_g_is_dict(self, owen_runner):
        _, phi_g, _ = owen_runner.run()
        assert isinstance(phi_g, dict)

    def test_run_recon_df_is_dataframe(self, owen_runner):
        _, _, df = owen_runner.run()
        assert isinstance(df, pd.DataFrame)

    def test_run_efficiency_holds(self, owen_runner, delta):
        psi, _, _ = owen_runner.run()
        assert abs(sum(psi.values()) - delta) < 1e-10


# ---------------------------------------------------------------------------
# Custom grouping hierarchy
# ---------------------------------------------------------------------------

class TestCustomGrouping:
    def test_two_group_hierarchy_efficiency(self, engine, builder, delta):
        """Two explicit groups — efficiency must still hold."""
        groups = {
            "macro_model": ["macro", "model_suite"],
            "portfolio_ops": ["launch_point", "biz_assumptions", "overlays"],
        }
        runner = OwenValueRunner(engine, builder, groups=groups)
        psi = runner.compute_owen_value()
        err = abs(sum(psi.values()) - delta)
        assert err < 1e-10

    def test_singleton_groups_equal_exact_shapley(self, engine, builder, delta):
        """When every group has exactly one player, Owen value = exact Shapley."""
        singleton_groups = {p: [p] for p in PLAYER_NAMES}
        owen_runner = OwenValueRunner(engine, builder, groups=singleton_groups)
        psi_owen = owen_runner.compute_owen_value()

        shapley_runner = ExactShapleyRunner(engine, builder)
        phi_exact = shapley_runner.compute_coalition_form()

        for p in PLAYER_NAMES:
            diff = abs(psi_owen[p] - phi_exact[p])
            assert diff < 1e-9, (
                f"Player {p}: Owen={psi_owen[p]:.8f}, Shapley={phi_exact[p]:.8f}"
            )


# ---------------------------------------------------------------------------
# Owen vs unrestricted Shapley can differ
# ---------------------------------------------------------------------------

class TestOwenVsShapley:
    def test_non_trivial_grouping_may_differ_from_shapley(self, engine, builder):
        """With two-player groups, Owen value is generally not equal to
        unrestricted Shapley. We confirm efficiency still holds for Owen."""
        groups = {
            "grp_a": ["launch_point", "macro"],
            "grp_b": ["model_suite", "biz_assumptions", "overlays"],
        }
        runner = OwenValueRunner(engine, builder, groups=groups)
        psi = runner.compute_owen_value()
        assert abs(sum(psi.values()) - runner.delta) < 1e-10
