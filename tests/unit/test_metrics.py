"""Unit tests for Sprint 7 — Extended Metrics."""

from __future__ import annotations

import numpy as np
import pytest

from chronoforge.evaluation.metrics import (
    bootstrap_metric,
    empirical_coverage,
    per_horizon_mae,
    regime_breakdown,
    regime_mask_offpeak,
    regime_mask_peak,
    regime_mask_summer,
    regime_mask_winter,
    wis,
)


# ---------------------------------------------------------------------------
# WIS (Weighted Interval Score)
# ---------------------------------------------------------------------------


class TestWis:
    def test_zero_for_zero_width_exact_hit(self) -> None:
        y = np.array([1.0])
        assert wis(y, y, y, alpha=0.1) == pytest.approx(0.0)

    def test_width_only_when_inside(self) -> None:
        # Interval [0, 2], y=1 → perfectly covered, WIS = width = 2
        y = np.array([1.0])
        assert wis(y, np.array([0.0]), np.array([2.0]), alpha=0.1) == pytest.approx(2.0)

    def test_penalty_upper_breach(self) -> None:
        # width=1, y=5 > upper=2 → penalty = (2/0.1)*(5-2) = 20*3 = 60 → WIS=61
        y = np.array([5.0])
        assert wis(y, np.array([1.0]), np.array([2.0]), alpha=0.1) == pytest.approx(61.0)

    def test_penalty_lower_breach(self) -> None:
        # width=2, y=-1 < lower=1 → penalty = (2/0.1)*(1-(-1)) = 20*2 = 40 → WIS=42
        y = np.array([-1.0])
        assert wis(y, np.array([1.0]), np.array([3.0]), alpha=0.1) == pytest.approx(42.0)

    def test_mean_over_multiple_observations(self) -> None:
        y = np.array([0.5, 5.0])
        lo = np.array([0.0, 0.0])
        hi = np.array([1.0, 1.0])
        # obs 0: inside → WIS = 1.0
        # obs 1: above, penalty = (2/0.1)*(5-1) = 80 → WIS = 1 + 80 = 81
        # mean = (1 + 81) / 2 = 41
        assert wis(y, lo, hi, alpha=0.1) == pytest.approx(41.0)

    def test_alpha_05_halves_penalty(self) -> None:
        # Halving alpha doubles the penalty coefficient
        y = np.array([5.0])
        lo = np.array([0.0])
        hi = np.array([1.0])
        wis_10 = wis(y, lo, hi, alpha=0.10)
        wis_05 = wis(y, lo, hi, alpha=0.05)
        assert wis_05 > wis_10


# ---------------------------------------------------------------------------
# Empirical coverage
# ---------------------------------------------------------------------------


class TestEmpiricalCoverage:
    def test_all_inside(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        assert empirical_coverage(y, y - 1, y + 1) == pytest.approx(1.0)

    def test_none_inside(self) -> None:
        y = np.array([10.0, 20.0])
        assert empirical_coverage(y, np.zeros(2), np.ones(2)) == pytest.approx(0.0)

    def test_boundary_inclusive(self) -> None:
        y = np.array([0.0, 1.0])
        lo = np.array([0.0, 0.0])
        hi = np.array([1.0, 1.0])
        assert empirical_coverage(y, lo, hi) == pytest.approx(1.0)

    def test_50_percent(self) -> None:
        y = np.array([0.5, 2.0])
        lo = np.zeros(2)
        hi = np.ones(2)
        assert empirical_coverage(y, lo, hi) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Bootstrap metric
# ---------------------------------------------------------------------------


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


class TestBootstrapMetric:
    def test_returns_three_values(self) -> None:
        y = np.ones(100)
        result = bootstrap_metric(_mae, y, y)
        assert len(result) == 3

    def test_point_estimate_is_correct(self) -> None:
        y = np.ones(50)
        y_pred = y + 2.0
        point, _, _ = bootstrap_metric(_mae, y, y_pred)
        assert point == pytest.approx(2.0)

    def test_ci_lo_le_point_le_ci_hi(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.normal(0, 1, 200)
        y_pred = y + rng.normal(0, 0.5, 200)
        point, ci_lo, ci_hi = bootstrap_metric(_mae, y, y_pred, n_boot=200)
        assert ci_lo <= point <= ci_hi

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            bootstrap_metric(_mae, np.ones(10), np.ones(9))

    def test_zero_residuals_give_zero_ci(self) -> None:
        y = np.ones(50)
        point, ci_lo, ci_hi = bootstrap_metric(_mae, y, y, n_boot=100)
        assert point == pytest.approx(0.0)
        assert ci_lo == pytest.approx(0.0)
        assert ci_hi == pytest.approx(0.0)

    def test_seed_reproducible(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.normal(0, 1, 100)
        y_pred = y + rng.normal(0, 0.3, 100)
        r1 = bootstrap_metric(_mae, y, y_pred, seed=42, n_boot=100)
        r2 = bootstrap_metric(_mae, y, y_pred, seed=42, n_boot=100)
        assert r1 == r2

    def test_ci_width_shrinks_with_more_data(self) -> None:
        rng = np.random.default_rng(7)
        y_small = rng.normal(0, 1, 30)
        y_large = rng.normal(0, 1, 300)
        # add random (not constant) noise so CI has non-zero width
        noise_s = rng.normal(0, 0.5, 30)
        noise_l = rng.normal(0, 0.5, 300)

        _, lo_s, hi_s = bootstrap_metric(_mae, y_small, y_small + noise_s, n_boot=500)
        _, lo_l, hi_l = bootstrap_metric(_mae, y_large, y_large + noise_l, n_boot=500)
        assert (hi_s - lo_s) > (hi_l - lo_l)


# ---------------------------------------------------------------------------
# Per-horizon MAE
# ---------------------------------------------------------------------------


class TestPerHorizonMae:
    def test_1d_input_returns_pointwise(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        yp = np.array([1.5, 2.5, 3.5])
        result = per_horizon_mae(y, yp)
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5])

    def test_2d_means_over_origins(self) -> None:
        y = np.array([[1.0, 2.0], [3.0, 4.0]])
        yp = np.array([[2.0, 2.0], [3.0, 5.0]])
        result = per_horizon_mae(y, yp)
        # h=0: |1-2| + |3-3| / 2 = 0.5, h=1: |2-2| + |4-5| / 2 = 0.5
        np.testing.assert_allclose(result, [0.5, 0.5])

    def test_output_shape_1d(self) -> None:
        y = np.ones(24)
        assert per_horizon_mae(y, y).shape == (24,)

    def test_output_shape_2d(self) -> None:
        y = np.ones((10, 24))
        assert per_horizon_mae(y, y).shape == (24,)


# ---------------------------------------------------------------------------
# Regime masks
# ---------------------------------------------------------------------------


class TestRegimeMasks:
    def test_peak_hours(self) -> None:
        hours = np.array([17, 18, 19, 22, 23])
        mask = regime_mask_peak(hours)
        assert list(mask) == [False, True, True, True, False]

    def test_offpeak_hours(self) -> None:
        hours = np.array([1, 2, 3, 5, 6])
        mask = regime_mask_offpeak(hours)
        assert list(mask) == [False, True, True, True, False]

    def test_winter_months(self) -> None:
        months = np.array([1, 2, 3, 11, 12])
        mask = regime_mask_winter(months)
        assert list(mask) == [True, True, False, False, True]

    def test_summer_months(self) -> None:
        months = np.array([5, 6, 7, 8, 9])
        mask = regime_mask_summer(months)
        assert list(mask) == [False, True, True, True, False]


# ---------------------------------------------------------------------------
# Regime breakdown
# ---------------------------------------------------------------------------


class TestRegimeBreakdown:
    def test_no_timestamps_returns_all_only(self) -> None:
        y = np.ones(100)
        result = regime_breakdown(y, y + 0.5)
        assert list(result.keys()) == ["all"]
        assert result["all"]["mae"] == pytest.approx(0.5)
        assert result["all"]["n"] == pytest.approx(100.0)

    def test_with_timestamps_returns_regimes(self) -> None:
        # Create an array spanning a full year to ensure all regimes appear
        base = np.datetime64("2023-01-01T18:00", "h")
        ts = np.array([base + np.timedelta64(i, "h") for i in range(8760)])
        y = np.ones(len(ts))
        result = regime_breakdown(y, y * 2.0, timestamps=ts)
        assert "all" in result
        assert "peak" in result
        assert result["all"]["mae"] == pytest.approx(1.0)

    def test_mae_is_correct(self) -> None:
        y = np.array([1.0, 2.0])
        yp = np.array([2.0, 2.0])  # error=[1, 0] → mean=0.5
        result = regime_breakdown(y, yp)
        assert result["all"]["mae"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# CRPS (light smoke test — uses properscoring)
# ---------------------------------------------------------------------------


class TestCrpsEnsemble:
    def test_zero_for_perfect_ensemble(self) -> None:
        from chronoforge.evaluation.metrics import crps_ensemble

        y = np.array([1.0, 2.0, 3.0])
        samples = np.column_stack([y] * 50)  # degenerate ensemble at truth
        score = crps_ensemble(y, samples)
        assert score == pytest.approx(0.0, abs=1e-6)

    def test_positive_for_imperfect_ensemble(self) -> None:
        from chronoforge.evaluation.metrics import crps_ensemble

        rng = np.random.default_rng(0)
        y = np.zeros(20)
        samples = rng.normal(5.0, 1.0, (20, 50))  # biased ensemble
        score = crps_ensemble(y, samples)
        assert score > 0.0
