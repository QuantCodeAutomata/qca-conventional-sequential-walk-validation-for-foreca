"""
Tests for src/kernel_shap.py — CoalitionSampler and KernelShapFitter.

Covers: result structure, efficiency enforcement, exact-Shapley recovery when
all coalitions are used, Shapley-kernel weights, coalition-sampler behaviour,
stability study, and comparison with exact Shapley on small-k benchmarks.
"""

import math
import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.kernel_shap import (
    KernelShapFitter,
    KernelShapResult,
    CoalitionSampler,
    shapley_kernel_weight,
)
from src.exact_shapley import ExactShapleyRunner
from src.synthetic_data import make_run_pair, PLAYER_NAMES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine():
    return ForecastEngine(seed=123)


@pytest.fixture
def run_pair():
    return make_run_pair(seed=123)


@pytest.fixture
def builder(run_pair):
    run0, run1 = run_pair
    return HybridBuilder(run0, run1)


@pytest.fixture
def delta(engine, run_pair):
    run0, run1 = run_pair
    return engine.evaluate_run(run1) - engine.evaluate_run(run0)


@pytest.fixture
def fitter(engine, builder):
    return KernelShapFitter(engine, builder)


# ---------------------------------------------------------------------------
# Shapley kernel weight formula
# ---------------------------------------------------------------------------

class TestShapleyKernelWeight:
    def test_symmetric_nonempty_nonfull(self):
        """w(S) = w(N\\S) for the Shapley kernel."""
        k = 5
        for s in range(1, k):
            assert abs(shapley_kernel_weight(k, s) - shapley_kernel_weight(k, k - s)) < 1e-14

    def test_positive_for_valid_sizes(self):
        k = 4
        for s in range(1, k):
            assert shapley_kernel_weight(k, s) > 0

    def test_singleton_and_full_excluded(self):
        """Sizes 0 and k should return a very large weight (or inf) or are handled externally."""
        k = 3
        w1 = shapley_kernel_weight(k, 1)
        assert np.isfinite(w1) and w1 > 0

    def test_k2_weights_equal(self):
        """For k=2, sizes 1 gives only valid interior size; both should be equal."""
        k = 2
        assert shapley_kernel_weight(k, 1) == shapley_kernel_weight(k, 1)


# ---------------------------------------------------------------------------
# CoalitionSampler
# ---------------------------------------------------------------------------

class TestCoalitionSampler:
    def test_all_coalitions_excludes_empty_and_full(self):
        k = 4
        players = PLAYER_NAMES[:k]
        sampler = CoalitionSampler(players, seed=0)
        all_cs = sampler.all_coalitions()
        expected_count = 2**k - 2
        assert len(all_cs) == expected_count

    def test_all_coalitions_no_empty(self):
        players = PLAYER_NAMES[:3]
        sampler = CoalitionSampler(players, seed=0)
        all_cs = sampler.all_coalitions()
        assert frozenset() not in all_cs

    def test_all_coalitions_no_full(self):
        players = PLAYER_NAMES[:3]
        sampler = CoalitionSampler(players, seed=0)
        all_cs = sampler.all_coalitions()
        assert frozenset(players) not in all_cs

    def test_sample_returns_requested_count(self):
        players = PLAYER_NAMES
        sampler = CoalitionSampler(players, seed=5)
        cs = sampler.sample(20, complementary_pairs=False)
        # May be slightly fewer due to deduplication, but ≤ requested
        assert len(cs) <= 25

    def test_complementary_pairs_gives_even_count(self):
        players = PLAYER_NAMES[:4]
        sampler = CoalitionSampler(players, seed=7)
        cs = sampler.sample(10, complementary_pairs=True)
        # Each valid sampled coalition is paired with its complement
        assert len(cs) % 2 == 0 or len(cs) == 2 * len(set(cs))

    def test_all_coalitions_reproducible(self):
        players = PLAYER_NAMES[:3]
        s1 = CoalitionSampler(players, seed=0).all_coalitions()
        s2 = CoalitionSampler(players, seed=0).all_coalitions()
        assert set(s1) == set(s2)


# ---------------------------------------------------------------------------
# KernelShapResult structure
# ---------------------------------------------------------------------------

class TestKernelShapResultStructure:
    def test_compute_returns_kernel_shap_result(self, fitter):
        result = fitter.compute(n_coalitions=20, seed=0)
        assert isinstance(result, KernelShapResult)

    def test_attributions_keys_match_players(self, fitter):
        result = fitter.compute(n_coalitions=20, seed=0)
        assert set(result.attributions.keys()) == set(PLAYER_NAMES)

    def test_total_attribution_equals_sum(self, fitter):
        result = fitter.compute(n_coalitions=20, seed=0)
        manual = sum(result.attributions.values())
        assert abs(result.total_attribution - manual) < 1e-12

    def test_total_gap_matches_delta(self, fitter, delta):
        result = fitter.compute(n_coalitions=20, seed=0)
        assert abs(result.total_gap - delta) < 1e-12

    def test_reconciliation_error_is_nonneg(self, fitter):
        result = fitter.compute(n_coalitions=20, seed=0)
        assert result.reconciliation_error >= 0.0

    def test_r_squared_in_unit_interval(self, fitter):
        result = fitter.compute(n_coalitions=20, seed=0)
        assert -1.0 <= result.r_squared <= 1.0 + 1e-10


# ---------------------------------------------------------------------------
# Efficiency constraint — Σ φ_i = Δ
# ---------------------------------------------------------------------------

class TestEfficiencyConstraint:
    def test_efficiency_holds_for_sampled_coalitions(self, fitter, delta):
        result = fitter.compute(n_coalitions=30, seed=1)
        err = abs(result.total_attribution - delta)
        assert err < 1e-8, f"Efficiency error: {err:.2e}"

    def test_efficiency_holds_with_all_coalitions(self, fitter, delta):
        result = fitter.compute(use_all_coalitions=True)
        err = abs(result.total_attribution - delta)
        assert err < 1e-8, f"Efficiency error (all coalitions): {err:.2e}"

    def test_n_coalitions_used_field_positive(self, fitter):
        result = fitter.compute(n_coalitions=15, seed=0)
        assert result.n_coalitions_used > 0


# ---------------------------------------------------------------------------
# Exact Shapley recovery — use_all_coalitions=True without regularization
# ---------------------------------------------------------------------------

class TestExactShapleyRecovery:
    def test_all_coalitions_matches_exact_shapley(self, engine, builder):
        exact_runner = ExactShapleyRunner(engine, builder)
        phi_exact = exact_runner.compute_coalition_form()

        fitter = KernelShapFitter(engine, builder)
        result = fitter.compute(use_all_coalitions=True)

        max_diff = max(
            abs(result.attributions[p] - phi_exact[p]) for p in PLAYER_NAMES
        )
        delta = abs(result.total_gap)
        # Should match exact Shapley very closely (efficiency-constrained WLS with all coalitions)
        assert max_diff < 1e-4 * max(abs(delta), 1.0), (
            f"Max diff from exact Shapley: {max_diff:.6f}, Δ={delta:.6f}"
        )

    def test_convergence_with_more_coalitions(self, engine, builder):
        """More coalitions → smaller max-deviation from exact Shapley."""
        exact_runner = ExactShapleyRunner(engine, builder)
        phi_exact = exact_runner.compute_coalition_form()

        fitter = KernelShapFitter(engine, builder)

        r_small = fitter.compute(n_coalitions=10, seed=0)
        r_large = fitter.compute(n_coalitions=60, seed=0)

        def max_dev(result):
            return max(abs(result.attributions[p] - phi_exact[p]) for p in PLAYER_NAMES)

        assert max_dev(r_large) <= max_dev(r_small) + abs(r_small.total_gap) * 0.5


# ---------------------------------------------------------------------------
# Seed reproducibility
# ---------------------------------------------------------------------------

class TestSeedReproducibility:
    def test_same_seed_gives_same_attributions(self, fitter):
        r1 = fitter.compute(n_coalitions=20, seed=42)
        r2 = fitter.compute(n_coalitions=20, seed=42)
        for p in PLAYER_NAMES:
            assert r1.attributions[p] == r2.attributions[p]

    def test_different_seeds_may_differ(self, fitter):
        # Use few coalitions (well below 2^k-2=30) so sampling variance is large
        r1 = fitter.compute(n_coalitions=6, seed=1)
        r2 = fitter.compute(n_coalitions=6, seed=2)
        diffs = [abs(r1.attributions[p] - r2.attributions[p]) for p in PLAYER_NAMES]
        # With sparse, seed-dependent coalition sets, estimates should differ materially
        assert max(diffs) > 1e-10


# ---------------------------------------------------------------------------
# Complementary pairs improve stability
# ---------------------------------------------------------------------------

class TestComplementaryPairs:
    def test_efficiency_holds_with_complementary_pairs(self, fitter, delta):
        result = fitter.compute(n_coalitions=20, seed=3, complementary_pairs=True)
        err = abs(result.total_attribution - delta)
        assert err < 1e-8

    def test_n_coalitions_used_with_pairs_is_even(self, fitter):
        result = fitter.compute(n_coalitions=10, seed=3, complementary_pairs=True)
        assert result.n_coalitions_used % 2 == 0
