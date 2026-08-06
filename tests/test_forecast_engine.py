"""
Tests for src/forecast_engine.py — ForecastEngine and HybridBuilder.

Covers: determinism, caching, gradient correctness, hybrid construction,
interpolation, and cache-stat accounting.
"""

import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.synthetic_data import (
    ALL_FEATURES,
    PLAYER_NAMES,
    PLAYER_FEATURES,
    make_run_pair,
    ForecastRun,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine() -> ForecastEngine:
    return ForecastEngine(seed=42)


@pytest.fixture
def run_pair():
    return make_run_pair(seed=42)


@pytest.fixture
def builder(run_pair):
    run0, run1 = run_pair
    return HybridBuilder(run0, run1)


# ---------------------------------------------------------------------------
# ForecastEngine — basic correctness
# ---------------------------------------------------------------------------

class TestForecastEngineBasics:
    def test_evaluate_returns_float(self, engine):
        x = np.zeros(len(ALL_FEATURES))
        result = engine.evaluate(x)
        assert isinstance(result, float)

    def test_evaluate_deterministic(self, engine):
        x = np.ones(len(ALL_FEATURES)) * 0.1
        assert engine.evaluate(x) == engine.evaluate(x)

    def test_evaluate_run(self, engine, run_pair):
        run0, run1 = run_pair
        f0_vec = engine.evaluate(run0.as_vector())
        f0_run = engine.evaluate_run(run0)
        assert abs(f0_vec - f0_run) < 1e-14

    def test_two_different_inputs_differ(self, engine, run_pair):
        run0, run1 = run_pair
        f0 = engine.evaluate_run(run0)
        f1 = engine.evaluate_run(run1)
        assert f0 != f1, "F(x⁰) must differ from F(x¹) for a non-trivial run pair"

    def test_seeds_produce_different_engines(self):
        e1 = ForecastEngine(seed=1)
        e2 = ForecastEngine(seed=99)
        x = np.ones(len(ALL_FEATURES)) * 0.5
        # Different seeds → different coefficients → different outputs
        assert e1.evaluate(x) != e2.evaluate(x)


# ---------------------------------------------------------------------------
# ForecastEngine — cache diagnostics
# ---------------------------------------------------------------------------

class TestForecastEngineCache:
    def test_cache_starts_empty(self, engine):
        stats = engine.cache_stats()
        assert stats["total_calls"] == 0
        assert stats["cache_hits"] == 0
        assert stats["cache_size"] == 0

    def test_first_call_registers_miss(self, engine):
        x = np.zeros(len(ALL_FEATURES))
        engine.evaluate(x)
        stats = engine.cache_stats()
        assert stats["total_calls"] == 1
        assert stats["cache_hits"] == 0
        assert stats["cache_misses"] == 1
        assert stats["cache_size"] == 1

    def test_repeated_call_registers_hit(self, engine):
        x = np.zeros(len(ALL_FEATURES))
        engine.evaluate(x)
        engine.evaluate(x)
        stats = engine.cache_stats()
        assert stats["total_calls"] == 2
        assert stats["cache_hits"] == 1
        assert stats["cache_size"] == 1  # only one unique vector

    def test_clear_cache_resets_all(self, engine):
        x = np.ones(len(ALL_FEATURES))
        engine.evaluate(x)
        engine.clear_cache()
        stats = engine.cache_stats()
        assert stats["total_calls"] == 0
        assert stats["cache_hits"] == 0
        assert stats["cache_size"] == 0

    def test_reset_stats_keeps_cache(self, engine):
        x = np.zeros(len(ALL_FEATURES))
        engine.evaluate(x)
        engine.reset_stats()
        stats = engine.cache_stats()
        assert stats["total_calls"] == 0
        assert stats["cache_hits"] == 0
        # Cache value is still there — next call will be a hit
        engine.evaluate(x)
        assert engine.cache_stats()["cache_hits"] == 1

    def test_distinct_inputs_each_stored(self, engine):
        for i in range(5):
            x = np.full(len(ALL_FEATURES), float(i))
            engine.evaluate(x)
        assert engine.cache_stats()["cache_size"] == 5


# ---------------------------------------------------------------------------
# ForecastEngine — gradient
# ---------------------------------------------------------------------------

class TestForecastEngineGradient:
    def test_gradient_shape(self, engine):
        x = np.ones(len(ALL_FEATURES)) * 0.3
        grad = engine.gradient(x)
        assert grad.shape == (len(ALL_FEATURES),)

    def test_gradient_finite_difference(self, engine):
        """Analytic gradient must match central finite differences within 1e-6."""
        rng = np.random.default_rng(7)
        x = rng.uniform(0.01, 0.5, size=len(ALL_FEATURES))
        eps = 1e-5
        grad_analytic = engine.gradient(x)
        for i in range(len(ALL_FEATURES)):
            xp = x.copy(); xp[i] += eps
            xm = x.copy(); xm[i] -= eps
            fd = (engine.evaluate(xp) - engine.evaluate(xm)) / (2 * eps)
            assert abs(grad_analytic[i] - fd) < 1e-6, (
                f"Feature {i}: analytic={grad_analytic[i]:.8f} fd={fd:.8f}"
            )

    def test_gradient_is_not_zero_everywhere(self, engine):
        x = np.ones(len(ALL_FEATURES)) * 0.2
        assert np.any(engine.gradient(x) != 0)


# ---------------------------------------------------------------------------
# HybridBuilder
# ---------------------------------------------------------------------------

class TestHybridBuilder:
    def test_empty_coalition_returns_x0(self, builder, run_pair):
        run0, _ = run_pair
        x = builder.build(frozenset())
        np.testing.assert_array_equal(x, run0.as_vector())

    def test_full_coalition_returns_x1(self, builder, run_pair):
        _, run1 = run_pair
        x = builder.build(frozenset(PLAYER_NAMES))
        np.testing.assert_array_equal(x, run1.as_vector())

    def test_single_player_coalition_switches_only_its_features(
        self, builder, run_pair
    ):
        run0, run1 = run_pair
        player = "macro"
        x = builder.build(frozenset([player]))
        macro_idxs = builder.player_feature_idx(player)
        all_idxs = list(range(len(ALL_FEATURES)))
        other_idxs = [i for i in all_idxs if i not in macro_idxs]
        # Switched features should match run1
        np.testing.assert_array_equal(x[macro_idxs], run1.as_vector()[macro_idxs])
        # Unswitched features should match run0
        np.testing.assert_array_equal(x[other_idxs], run0.as_vector()[other_idxs])

    def test_player_feature_idx_covers_all_features(self, builder):
        all_idx = sorted(
            idx
            for player in PLAYER_NAMES
            for idx in builder.player_feature_idx(player)
        )
        assert all_idx == list(range(len(ALL_FEATURES)))

    def test_interpolate_alpha_zero(self, builder, run_pair):
        run0, _ = run_pair
        np.testing.assert_allclose(builder.interpolate(0.0), run0.as_vector())

    def test_interpolate_alpha_one(self, builder, run_pair):
        _, run1 = run_pair
        np.testing.assert_allclose(builder.interpolate(1.0), run1.as_vector())

    def test_interpolate_midpoint(self, builder, run_pair):
        run0, run1 = run_pair
        mid = builder.interpolate(0.5)
        expected = 0.5 * (run0.as_vector() + run1.as_vector())
        np.testing.assert_allclose(mid, expected)

    def test_delta_vector_equals_x1_minus_x0(self, builder, run_pair):
        run0, run1 = run_pair
        expected = run1.as_vector() - run0.as_vector()
        np.testing.assert_allclose(builder.delta(), expected)

    def test_build_sequential_step_zero(self, builder, run_pair):
        run0, _ = run_pair
        perm = PLAYER_NAMES
        x = builder.build_sequential(perm, 0)
        np.testing.assert_array_equal(x, run0.as_vector())

    def test_build_sequential_step_k(self, builder, run_pair):
        _, run1 = run_pair
        perm = PLAYER_NAMES
        k = len(perm)
        x = builder.build_sequential(perm, k)
        np.testing.assert_array_equal(x, run1.as_vector())

    def test_x0_x1_attributes(self, builder, run_pair):
        run0, run1 = run_pair
        np.testing.assert_array_equal(builder.x0, run0.as_vector())
        np.testing.assert_array_equal(builder.x1, run1.as_vector())
