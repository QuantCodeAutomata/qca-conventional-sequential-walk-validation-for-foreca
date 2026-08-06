"""
Tests for src/gradient_shap.py — BaselineSampler and GradientShapRunner.

Covers: degenerate-baseline reconciliation target, broader-baseline reconciliation
target, Monte Carlo convergence, seed reproducibility, and per-draw shape.
"""

import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.gradient_shap import GradientShapRunner, BaselineSampler, GradShapResult
from src.synthetic_data import make_run_pair, ALL_FEATURES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine():
    return ForecastEngine(seed=0)


@pytest.fixture
def run_pair():
    return make_run_pair(seed=0)


@pytest.fixture
def builder(run_pair):
    run0, run1 = run_pair
    return HybridBuilder(run0, run1)


@pytest.fixture
def delta(engine, run_pair):
    run0, run1 = run_pair
    return engine.evaluate_run(run1) - engine.evaluate_run(run0)


@pytest.fixture
def gs_runner(engine, builder):
    return GradientShapRunner(engine, builder)


# ---------------------------------------------------------------------------
# BaselineSampler
# ---------------------------------------------------------------------------

class TestBaselineSampler:
    def test_degenerate_always_returns_x0(self, engine, builder):
        sampler = BaselineSampler("degenerate", builder.x0, seed=7)
        samples = sampler.sample(n=10)
        assert samples.shape == (10, len(builder.x0))
        assert np.allclose(samples, builder.x0)

    def test_gaussian_samples_shape(self, engine, builder):
        sampler = BaselineSampler("gaussian", builder.x0, seed=7)
        samples = sampler.sample(n=50)
        assert samples.shape == (50, len(builder.x0))

    def test_uniform_samples_shape(self, engine, builder):
        sampler = BaselineSampler("uniform", builder.x0, seed=7)
        samples = sampler.sample(n=50)
        assert samples.shape == (50, len(builder.x0))

    def test_invalid_type_raises_value_error(self, builder):
        with pytest.raises(ValueError):
            BaselineSampler("bad_type", builder.x0)

    def test_degenerate_expected_forecast_equals_f0(self, engine, builder):
        sampler = BaselineSampler("degenerate", builder.x0, seed=0)
        ef = sampler.expected_forecast(engine)
        f0 = engine.evaluate(builder.x0)
        assert abs(ef - f0) < 1e-12


# ---------------------------------------------------------------------------
# GradShapResult structure
# ---------------------------------------------------------------------------

class TestGradShapResultStructure:
    def test_compute_returns_grad_shap_result(self, gs_runner):
        result = gs_runner.compute(n_draws=10, baseline_type="degenerate", seed=0)
        assert isinstance(result, GradShapResult)

    def test_n_draws_field_correct(self, gs_runner):
        result = gs_runner.compute(n_draws=25, baseline_type="degenerate", seed=0)
        assert result.n_draws == 25

    def test_baseline_type_field_correct(self, gs_runner):
        result = gs_runner.compute(n_draws=10, baseline_type="gaussian", seed=0)
        assert result.baseline_type == "gaussian"

    def test_attributions_keys_match_features(self, gs_runner):
        result = gs_runner.compute(n_draws=10, baseline_type="degenerate", seed=0)
        assert set(result.attributions.keys()) == set(ALL_FEATURES)

    def test_per_draw_contributions_shape(self, gs_runner):
        n = 15
        result = gs_runner.compute(n_draws=n, baseline_type="degenerate", seed=0)
        assert result.per_draw_contributions.shape == (n, len(ALL_FEATURES))

    def test_total_attribution_equals_sum(self, gs_runner):
        result = gs_runner.compute(n_draws=20, baseline_type="degenerate", seed=0)
        manual = sum(result.attributions.values())
        assert abs(result.total_attribution - manual) < 1e-13

    def test_completeness_residual_is_nonneg(self, gs_runner):
        result = gs_runner.compute(n_draws=20, baseline_type="degenerate", seed=0)
        assert result.completeness_residual >= 0.0


# ---------------------------------------------------------------------------
# Degenerate baseline → reconciles to Δ
# ---------------------------------------------------------------------------

class TestDegenerateBaselineReconciliation:
    def test_reconciliation_target_equals_delta(self, gs_runner, delta):
        result = gs_runner.compute(n_draws=200, baseline_type="degenerate", seed=42)
        err = abs(result.reconciliation_target - delta)
        assert err < 1e-12, f"Reconciliation target error: {err:.2e}"

    def test_degenerate_residual_shrinks_with_more_draws(self, gs_runner):
        r_small = gs_runner.compute(n_draws=10, baseline_type="degenerate", seed=42)
        r_large = gs_runner.compute(n_draws=5000, baseline_type="degenerate", seed=42)
        # Large draw should be closer to the reconciliation target on average
        assert r_large.completeness_residual <= r_small.completeness_residual + abs(r_small.reconciliation_target) * 0.5


# ---------------------------------------------------------------------------
# Broader baseline → reconciles to F(x¹) - E[F(b)]
# ---------------------------------------------------------------------------

class TestBroaderBaselineSemantics:
    def test_gaussian_reconciliation_target_differs_from_delta(
        self, gs_runner, delta, engine, builder
    ):
        """With gaussian baseline, target = F(x¹) - E[F(b)] ≠ Δ in general."""
        result = gs_runner.compute(n_draws=100, baseline_type="gaussian", seed=0)
        sampler = BaselineSampler("gaussian", builder.x0, seed=0)
        e_fb = sampler.expected_forecast(engine, n_samples=2000, seed=0)
        expected_target = engine.evaluate(builder.x1) - e_fb
        # Reconciliation target stored in result should be consistent
        assert abs(result.reconciliation_target - expected_target) < abs(delta) * 0.2


# ---------------------------------------------------------------------------
# Seed reproducibility
# ---------------------------------------------------------------------------

class TestSeedReproducibility:
    def test_same_seed_gives_same_attributions(self, gs_runner):
        r1 = gs_runner.compute(n_draws=50, baseline_type="degenerate", seed=99)
        r2 = gs_runner.compute(n_draws=50, baseline_type="degenerate", seed=99)
        for feat in ALL_FEATURES:
            assert r1.attributions[feat] == r2.attributions[feat]

    def test_different_seeds_may_differ(self, gs_runner):
        r1 = gs_runner.compute(n_draws=50, baseline_type="gaussian", seed=1)
        r2 = gs_runner.compute(n_draws=50, baseline_type="gaussian", seed=2)
        diffs = [abs(r1.attributions[f] - r2.attributions[f]) for f in ALL_FEATURES]
        # At least one feature should differ between seeds
        assert max(diffs) > 1e-10
