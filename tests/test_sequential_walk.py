"""
Tests for src/sequential_walk.py — SequentialWalkRunner.

Covers: telescoping identity, order dependence, multi-walk runs,
dispersion summary, WalkResult structure, edge cases.
"""

import math
import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.sequential_walk import SequentialWalkRunner, WalkResult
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
def runner(engine, builder):
    return SequentialWalkRunner(engine, builder)


@pytest.fixture
def f0_f1(engine, run_pair):
    run0, run1 = run_pair
    f0 = engine.evaluate_run(run0)
    f1 = engine.evaluate_run(run1)
    return f0, f1


# ---------------------------------------------------------------------------
# WalkResult structure
# ---------------------------------------------------------------------------

class TestWalkResultStructure:
    def test_walk_result_returns_correct_type(self, runner):
        result = runner.run_walk(PLAYER_NAMES)
        assert isinstance(result, WalkResult)

    def test_permutation_stored(self, runner):
        perm = PLAYER_NAMES[:]
        result = runner.run_walk(perm)
        assert result.permutation == perm

    def test_step_forecasts_length(self, runner):
        result = runner.run_walk(PLAYER_NAMES)
        # k+1 forecast values: x^(π,0), …, x^(π,k)
        assert len(result.step_forecasts) == len(PLAYER_NAMES) + 1

    def test_step_contributions_keys(self, runner):
        result = runner.run_walk(PLAYER_NAMES)
        assert set(result.step_contributions.keys()) == set(PLAYER_NAMES)

    def test_total_gap_stored(self, runner, engine, run_pair):
        run0, run1 = run_pair
        delta = engine.evaluate_run(run1) - engine.evaluate_run(run0)
        result = runner.run_walk(PLAYER_NAMES)
        assert abs(result.total_gap - delta) < 1e-12


# ---------------------------------------------------------------------------
# Telescoping / reconciliation identity — paper Eq. key property
# ---------------------------------------------------------------------------

class TestTelescopingIdentity:
    def test_contributions_sum_to_delta_canonical_order(self, runner, f0_f1):
        f0, f1 = f0_f1
        delta = f1 - f0
        result = runner.run_walk(PLAYER_NAMES)
        total = sum(result.step_contributions.values())
        assert abs(total - delta) < 1e-10, (
            f"Telescoping failed: Σ contributions={total:.8f}, Δ={delta:.8f}"
        )

    def test_reconciliation_error_near_zero(self, runner):
        result = runner.run_walk(PLAYER_NAMES)
        assert result.reconciliation_error < 1e-10

    def test_step_forecasts_differences_equal_contributions(self, runner):
        result = runner.run_walk(PLAYER_NAMES)
        perm = result.permutation
        for j, player in enumerate(perm):
            step_diff = result.step_forecasts[j + 1] - result.step_forecasts[j]
            contrib = result.step_contributions[player]
            assert abs(step_diff - contrib) < 1e-12, (
                f"Player {player}: step diff={step_diff:.8f}, contrib={contrib:.8f}"
            )

    def test_step_forecasts_start_at_f0(self, runner, f0_f1):
        f0, _ = f0_f1
        result = runner.run_walk(PLAYER_NAMES)
        assert abs(result.step_forecasts[0] - f0) < 1e-12

    def test_step_forecasts_end_at_f1(self, runner, f0_f1):
        _, f1 = f0_f1
        result = runner.run_walk(PLAYER_NAMES)
        assert abs(result.step_forecasts[-1] - f1) < 1e-12

    def test_reversed_order_also_telescopes(self, runner, f0_f1):
        f0, f1 = f0_f1
        delta = f1 - f0
        perm_rev = list(reversed(PLAYER_NAMES))
        result = runner.run_walk(perm_rev)
        total = sum(result.step_contributions.values())
        assert abs(total - delta) < 1e-10

    def test_random_permutation_telescopes(self, runner, f0_f1):
        f0, f1 = f0_f1
        delta = f1 - f0
        rng = np.random.default_rng(7)
        perm = rng.permutation(PLAYER_NAMES).tolist()
        result = runner.run_walk(perm)
        total = sum(result.step_contributions.values())
        assert abs(total - delta) < 1e-10


# ---------------------------------------------------------------------------
# Order dependence — paper requirement
# ---------------------------------------------------------------------------

class TestOrderDependence:
    def test_different_orders_produce_different_attributions(self, runner):
        perm_a = PLAYER_NAMES[:]
        perm_b = list(reversed(PLAYER_NAMES))
        res_a = runner.run_walk(perm_a)
        res_b = runner.run_walk(perm_b)
        # At least one player's attribution must differ between orders
        diffs = [
            abs(res_a.step_contributions[p] - res_b.step_contributions[p])
            for p in PLAYER_NAMES
        ]
        assert max(diffs) > 1e-12, (
            "All attributions are identical under reversed order — "
            "engine may be linear; confirm nonlinearity."
        )

    def test_multiple_orders_each_telescope(self, runner, f0_f1):
        f0, f1 = f0_f1
        delta = f1 - f0
        results = runner.run_multiple_walks(n_orders=4, seed=0)
        for res in results:
            total = sum(res.step_contributions.values())
            assert abs(total - delta) < 1e-10


# ---------------------------------------------------------------------------
# run_multiple_walks
# ---------------------------------------------------------------------------

class TestRunMultipleWalks:
    def test_returns_list_of_walk_results(self, runner):
        results = runner.run_multiple_walks(n_orders=3, seed=99)
        assert all(isinstance(r, WalkResult) for r in results)

    def test_correct_number_of_walks(self, runner):
        n = 5
        results = runner.run_multiple_walks(n_orders=n, seed=1)
        assert len(results) == n

    def test_seed_reproducibility(self, runner):
        res_a = runner.run_multiple_walks(n_orders=4, seed=77)
        res_b = runner.run_multiple_walks(n_orders=4, seed=77)
        for a, b in zip(res_a, res_b):
            assert a.permutation == b.permutation


# ---------------------------------------------------------------------------
# order_sensitivity_summary
# ---------------------------------------------------------------------------

class TestOrderSensitivitySummary:
    def test_summary_contains_all_players(self, runner):
        results = runner.run_multiple_walks(n_orders=4, seed=0)
        summary = runner.order_sensitivity_summary(results)
        for player in PLAYER_NAMES:
            assert player in summary.index

    def test_summary_std_non_negative(self, runner):
        results = runner.run_multiple_walks(n_orders=4, seed=0)
        summary = runner.order_sensitivity_summary(results)
        assert (summary["std"] >= 0).all()

    def test_summary_range_non_negative(self, runner):
        results = runner.run_multiple_walks(n_orders=4, seed=0)
        summary = runner.order_sensitivity_summary(results)
        if "range" in summary.columns:
            assert (summary["range"] >= 0).all()


# ---------------------------------------------------------------------------
# contributions_dataframe
# ---------------------------------------------------------------------------

class TestContributionsDataframe:
    def test_dataframe_shape(self, runner):
        results = runner.run_multiple_walks(n_orders=3, seed=0)
        df = runner.contributions_dataframe(results)
        assert df.shape == (3, len(PLAYER_NAMES))

    def test_each_row_sums_to_delta(self, runner, f0_f1):
        f0, f1 = f0_f1
        delta = f1 - f0
        results = runner.run_multiple_walks(n_orders=4, seed=0)
        df = runner.contributions_dataframe(results)
        row_sums = df.sum(axis=1)
        assert (row_sums - delta).abs().max() < 1e-10


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_player_walk(self, engine, run_pair):
        """Walk with a single player: contribution equals full Delta."""
        run0, run1 = run_pair
        # Build a mini run pair with only one player feature
        from src.synthetic_data import PLAYER_FEATURES, ALL_FEATURES
        from src.forecast_engine import ForecastEngine, HybridBuilder

        eng = ForecastEngine(seed=0)
        bld = HybridBuilder(run0, run1)
        # Just run with one-player subset
        one_player = ["macro"]
        runner_1 = SequentialWalkRunner(eng, bld, players=one_player)
        result = runner_1.run_walk(one_player)
        assert len(result.step_contributions) == 1
        # Contribution must equal the gap for this one-player walk
        c = list(result.step_contributions.values())[0]
        delta = result.total_gap
        assert abs(c - delta) < 1e-10

    def test_custom_player_subset(self, engine, builder):
        sub = ["macro", "overlays"]
        runner_sub = SequentialWalkRunner(engine, builder, players=sub)
        result = runner_sub.run_walk(sub)
        assert set(result.step_contributions.keys()) == set(sub)
        total = sum(result.step_contributions.values())
        assert abs(total - result.total_gap) < 1e-10
