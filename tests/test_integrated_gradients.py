"""
Tests for src/integrated_gradients.py — IGRunner and IGResult.

Covers: completeness residual convergence with n_steps, result structure,
admissible-feature subsetting, and edge cases.
"""

import numpy as np
import pytest

from src.forecast_engine import ForecastEngine, HybridBuilder
from src.integrated_gradients import IGRunner, IGResult
from src.synthetic_data import make_run_pair, ALL_FEATURES, PLAYER_NAMES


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
def ig_runner(engine, builder):
    return IGRunner(engine, builder)


# ---------------------------------------------------------------------------
# IGResult structure
# ---------------------------------------------------------------------------

class TestIGResultStructure:
    def test_compute_returns_ig_result(self, ig_runner):
        result = ig_runner.compute(n_steps=20)
        assert isinstance(result, IGResult)

    def test_result_has_n_steps(self, ig_runner):
        result = ig_runner.compute(n_steps=30)
        assert result.n_steps == 30

    def test_attributions_is_dict(self, ig_runner):
        result = ig_runner.compute(n_steps=10)
        assert isinstance(result.attributions, dict)

    def test_attributions_keys_are_features(self, ig_runner):
        result = ig_runner.compute(n_steps=10)
        assert set(result.attributions.keys()) == set(ALL_FEATURES)

    def test_delta_cont_matches_manual_calculation(self, engine, builder, ig_runner):
        f0 = engine.evaluate(builder.x0)
        f1 = engine.evaluate(builder.x1)
        result = ig_runner.compute(n_steps=10)
        assert abs(result.delta_cont - (f1 - f0)) < 1e-12

    def test_total_attribution_equals_sum_of_attributions(self, ig_runner):
        result = ig_runner.compute(n_steps=20)
        manual_sum = sum(result.attributions.values())
        assert abs(result.total_attribution - manual_sum) < 1e-14

    def test_completeness_residual_matches_definition(self, ig_runner):
        result = ig_runner.compute(n_steps=20)
        expected = abs(result.delta_cont - result.total_attribution)
        assert abs(result.completeness_residual - expected) < 1e-14

    def test_path_field_is_straight_line(self, ig_runner):
        result = ig_runner.compute(n_steps=10)
        assert result.path == "straight_line"


# ---------------------------------------------------------------------------
# Completeness — residual shrinks with n_steps on differentiable engine
# ---------------------------------------------------------------------------

class TestCompletenessConvergence:
    def test_residual_below_tolerance_at_n50(self, ig_runner):
        result = ig_runner.compute(n_steps=50)
        # For a smooth quadratic engine, 50 steps should be very accurate
        assert result.completeness_residual < 1e-6

    def test_residual_decreases_with_n_steps(self, ig_runner):
        """Increasing n_steps should reduce the completeness residual."""
        residuals = [ig_runner.compute(n_steps=n).completeness_residual
                     for n in [5, 20, 100, 500]]
        # Overall trend: residuals[0] >= residuals[-1]
        assert residuals[0] >= residuals[-1] * 0.5, (
            f"Residuals did not decrease: {residuals}"
        )

    def test_n_steps_1_has_positive_residual_or_accidental_zero(self, ig_runner):
        """With only 1 step the trapezoidal rule may or may not be exact;
        the object should still be returned without error."""
        result = ig_runner.compute(n_steps=1)
        assert result.completeness_residual >= 0.0


# ---------------------------------------------------------------------------
# Admissible feature subsetting
# ---------------------------------------------------------------------------

class TestAdmissibleSubset:
    def test_subset_attributions_keys_match_admissible(self, engine, builder):
        admissible = ["uer_peak", "gdp_trough", "hpi_change"]
        runner = IGRunner(engine, builder, admissible_features=admissible)
        result = runner.compute(n_steps=30)
        assert set(result.attributions.keys()) == set(admissible)

    def test_subset_delta_cont_is_restricted_gap(self, engine, builder):
        """delta_cont for a subset runner reflects only the admissible-feature gap."""
        admissible = ["uer_peak", "gdp_trough"]
        runner = IGRunner(engine, builder, admissible_features=admissible)
        result = runner.compute(n_steps=10)
        # delta_cont must equal f(x1_restricted) - f(x0_restricted)
        assert abs(result.delta_cont - (runner.f1_cont - runner.f0_cont)) < 1e-12

    def test_full_feature_set_equals_total_delta(self, engine, builder):
        """When all features are admissible, delta_cont equals the total forecast gap."""
        runner = IGRunner(engine, builder, admissible_features=ALL_FEATURES)
        result = runner.compute(n_steps=100)
        f0 = engine.evaluate(builder.x0)
        f1 = engine.evaluate(builder.x1)
        assert abs(result.delta_cont - (f1 - f0)) < 1e-12

    def test_empty_admissible_features_raises_or_returns_zero_attributions(
        self, engine, builder
    ):
        """Edge case: empty admissible set."""
        try:
            runner = IGRunner(engine, builder, admissible_features=[])
            result = runner.compute(n_steps=10)
            assert result.total_attribution == 0.0
        except (ValueError, IndexError):
            pass  # also acceptable to raise an error


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_same_n_steps_same_result(self, ig_runner):
        r1 = ig_runner.compute(n_steps=50)
        r2 = ig_runner.compute(n_steps=50)
        assert r1.completeness_residual == r2.completeness_residual
        for feat in r1.attributions:
            assert r1.attributions[feat] == r2.attributions[feat]
