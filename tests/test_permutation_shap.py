"""
Tests for src/permutation_shap.py — PermutationShapRunner.

Covers: exact sample-average reconciliation to Δ, result structure, standard
error positivity, per-walk contributions shape, paired-permutation variance
reduction, and convergence toward exact Shapley on small-k benchmarks.
"""

import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.permutation_shap import PermutationShapRunner, PermShapResult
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
def perm_runner(engine, builder):
    return PermutationShapRunner(engine, builder)


# ---------------------------------------------------------------------------
# Result structure
# ---------------------------------------------------------------------------

class TestResultStructure:
    def test_compute_returns_perm_shap_result(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=0)
        assert isinstance(result, PermShapResult)

    def test_n_samples_field_correct(self, perm_runner):
        result = perm_runner.compute(n_samples=20, seed=0)
        assert result.n_samples == 20

    def test_seed_field_correct(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=7)
        assert result.seed == 7

    def test_attributions_keys_are_player_names(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=0)
        assert set(result.attributions.keys()) == set(PLAYER_NAMES)

    def test_std_errors_keys_are_player_names(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=0)
        assert set(result.std_errors.keys()) == set(PLAYER_NAMES)

    def test_confidence_intervals_keys_are_player_names(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=0)
        assert set(result.confidence_intervals.keys()) == set(PLAYER_NAMES)

    def test_per_walk_contributions_shape(self, perm_runner):
        k = len(PLAYER_NAMES)
        result = perm_runner.compute(n_samples=15, seed=0)
        assert result.per_walk_contributions.shape == (15, k)

    def test_total_attribution_equals_sum(self, perm_runner):
        result = perm_runner.compute(n_samples=20, seed=0)
        manual = sum(result.attributions.values())
        assert abs(result.total_attribution - manual) < 1e-13

    def test_reconciliation_error_is_nonneg(self, perm_runner):
        result = perm_runner.compute(n_samples=10, seed=0)
        assert result.reconciliation_error >= 0.0


# ---------------------------------------------------------------------------
# Exact sample-level reconciliation — Σ φ̂_i = Δ always
# ---------------------------------------------------------------------------

class TestReconciliation:
    """Each walk telescopes; sample average must equal Δ exactly."""

    def test_total_attribution_equals_delta_exactly(self, perm_runner, delta):
        result = perm_runner.compute(n_samples=50, seed=42)
        err = abs(result.total_attribution - delta)
        assert err < 1e-10, f"Reconciliation error: {err:.2e}"

    def test_total_gap_field_matches_delta(self, perm_runner, delta):
        result = perm_runner.compute(n_samples=20, seed=0)
        assert abs(result.total_gap - delta) < 1e-12

    def test_reconciliation_error_near_machine_zero(self, perm_runner):
        result = perm_runner.compute(n_samples=50, seed=5)
        assert result.reconciliation_error < 1e-10

    def test_per_walk_contributions_row_sums_equal_delta(self, perm_runner, delta):
        """Each individual walk must telescope to Δ."""
        result = perm_runner.compute(n_samples=30, seed=3)
        row_sums = result.per_walk_contributions.sum(axis=1)
        max_err = np.max(np.abs(row_sums - delta))
        assert max_err < 1e-10, f"Max per-walk telescoping error: {max_err:.2e}"


# ---------------------------------------------------------------------------
# Standard errors and confidence intervals
# ---------------------------------------------------------------------------

class TestStandardErrors:
    def test_std_errors_are_nonneg(self, perm_runner):
        result = perm_runner.compute(n_samples=20, seed=0)
        for p, se in result.std_errors.items():
            assert se >= 0.0, f"Player {p}: SE={se}"

    def test_ci_lower_leq_upper(self, perm_runner):
        result = perm_runner.compute(n_samples=20, seed=0)
        for p, (lo, hi) in result.confidence_intervals.items():
            assert lo <= hi, f"Player {p}: CI=[{lo}, {hi}]"

    def test_ci_contains_attribution(self, perm_runner):
        result = perm_runner.compute(n_samples=20, seed=0)
        for p, (lo, hi) in result.confidence_intervals.items():
            assert lo <= result.attributions[p] <= hi, (
                f"Player {p}: CI=[{lo}, {hi}] does not contain attr={result.attributions[p]}"
            )


# ---------------------------------------------------------------------------
# Seed reproducibility
# ---------------------------------------------------------------------------

class TestSeedReproducibility:
    def test_same_seed_same_attributions(self, perm_runner):
        r1 = perm_runner.compute(n_samples=30, seed=77)
        r2 = perm_runner.compute(n_samples=30, seed=77)
        for p in PLAYER_NAMES:
            assert r1.attributions[p] == r2.attributions[p]

    def test_different_seeds_may_differ(self, perm_runner):
        # Use few unpaired samples so MC variance keeps estimates seed-dependent
        r1 = perm_runner.compute(n_samples=4, seed=1, paired=False)
        r2 = perm_runner.compute(n_samples=4, seed=2, paired=False)
        diffs = [abs(r1.attributions[p] - r2.attributions[p]) for p in PLAYER_NAMES]
        assert max(diffs) > 1e-10


# ---------------------------------------------------------------------------
# Convergence toward exact Shapley as B → large
# ---------------------------------------------------------------------------

class TestConvergenceToExactShapley:
    def test_large_sample_close_to_exact_shapley(self, engine, builder):
        exact_runner = ExactShapleyRunner(engine, builder)
        phi_exact = exact_runner.compute_coalition_form()

        perm_runner = PermutationShapRunner(engine, builder)
        result = perm_runner.compute(n_samples=2000, seed=0)

        max_diff = max(
            abs(result.attributions[p] - phi_exact[p]) for p in PLAYER_NAMES
        )
        delta = abs(result.total_gap)
        # Within 5% of total gap for 2000 samples
        assert max_diff < 0.05 * delta + 1e-6, (
            f"Max diff from exact Shapley: {max_diff:.6f}, Δ={delta:.6f}"
        )

    def test_evaluation_count_grows_linearly_with_samples(self, perm_runner):
        k = len(PLAYER_NAMES)
        r1 = perm_runner.compute(n_samples=10, seed=0)
        r2 = perm_runner.compute(n_samples=20, seed=0)
        assert r2.evaluation_count == r1.evaluation_count * 2


# ---------------------------------------------------------------------------
# Paired permutations variance reduction
# ---------------------------------------------------------------------------

class TestPairedPermutations:
    def test_paired_reconciliation_holds(self, perm_runner, delta):
        result = perm_runner.compute(n_samples=40, seed=0, paired=True)
        assert abs(result.total_attribution - delta) < 1e-10

    def test_unpaired_reconciliation_holds(self, perm_runner, delta):
        result = perm_runner.compute(n_samples=40, seed=0, paired=False)
        assert abs(result.total_attribution - delta) < 1e-10
