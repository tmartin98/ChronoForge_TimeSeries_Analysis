"""Unit tests for Sprint 6 — Conformal Prediction.

All tests use synthetic in-memory data; no network, no files.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from chronoforge.models.naive import NaiveForecaster
from chronoforge.postprocess.conformal import (
    SplitConformalWrapper,
    adaptive_conformal_update,
    coverage_fraction,
    coverage_report,
    rolling_coverage,
    winkler_score,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _hourly_series(n: int = 300, seed: int = 0) -> pl.DataFrame:
    """Synthetic hourly series with daily seasonality + Gaussian noise."""
    rng = np.random.default_rng(seed)
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    t = np.arange(n, dtype=float)
    y = 50.0 + 10.0 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 3, n)
    return pl.DataFrame(
        {
            "timestamp": [base + timedelta(hours=i) for i in range(n)],
            "y": y,
        }
    )


def _make_conformal_wrapper(
    alpha: float = 0.1,
    n_train: int = 240,
    n_cal: int = 60,
) -> SplitConformalWrapper:
    """Fit NaiveForecaster and wrap it with split conformal calibration."""
    df = _hourly_series(n_train + n_cal)
    train, cal = df[:n_train], df[n_train:]

    model = NaiveForecaster()
    model.fit(train)

    last_val = train["y"].tail(1).item()
    cal_pred = np.full(len(cal), last_val)
    cal_true = cal["y"].to_numpy()

    return SplitConformalWrapper.from_calibration(model, cal_true, cal_pred, alpha=alpha)


# ---------------------------------------------------------------------------
# SplitConformalWrapper — construction and calibration
# ---------------------------------------------------------------------------


class TestSplitConformalWrapperCalibration:
    def test_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            SplitConformalWrapper(NaiveForecaster(), alpha=0.0)

    def test_invalid_alpha_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            SplitConformalWrapper(NaiveForecaster(), alpha=1.0)

    def test_calibrate_sets_positive_q_hat(self) -> None:
        wrapper = SplitConformalWrapper(NaiveForecaster(), alpha=0.1)
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.9, 4.5, 4.8])
        wrapper.calibrate(y_true, y_pred)
        assert wrapper._q_hat is not None
        assert wrapper._q_hat > 0.0

    def test_calibrate_mismatched_lengths_raises(self) -> None:
        wrapper = SplitConformalWrapper(NaiveForecaster(), alpha=0.1)
        with pytest.raises(ValueError, match="same length"):
            wrapper.calibrate(np.array([1.0, 2.0]), np.array([1.0]))

    def test_predict_before_calibrate_raises(self) -> None:
        df = _hourly_series(200)
        model = NaiveForecaster()
        model.fit(df)
        wrapper = SplitConformalWrapper(model, alpha=0.1)
        with pytest.raises(RuntimeError, match="calibrate"):
            wrapper.predict(24)

    def test_finite_sample_level_clipped_to_one(self) -> None:
        """Very small calibration set: level should clip to 1.0 without error."""
        wrapper = SplitConformalWrapper(NaiveForecaster(), alpha=0.01)
        wrapper.calibrate(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        assert wrapper._q_hat == pytest.approx(0.0, abs=1e-9)

    def test_from_calibration_classmethod(self) -> None:
        model = NaiveForecaster()
        wrapper = SplitConformalWrapper.from_calibration(
            model,
            y_cal_true=np.array([1.0, 2.0, 3.0]),
            y_cal_pred=np.array([1.1, 1.9, 3.2]),
            alpha=0.2,
        )
        assert wrapper._q_hat is not None
        assert wrapper.alpha == 0.2


# ---------------------------------------------------------------------------
# SplitConformalWrapper — predict output
# ---------------------------------------------------------------------------


class TestSplitConformalWrapperPredict:
    def test_returns_correct_horizon(self) -> None:
        wrapper = _make_conformal_wrapper()
        result = wrapper.predict(24)
        assert len(result.point) == 24

    def test_quantiles_columns(self) -> None:
        wrapper = _make_conformal_wrapper()
        result = wrapper.predict(24)
        assert result.quantiles is not None
        assert "y_lo" in result.quantiles.columns
        assert "y_hi" in result.quantiles.columns
        assert "timestamp" in result.quantiles.columns

    def test_y_lo_le_y_hat_le_y_hi(self) -> None:
        wrapper = _make_conformal_wrapper()
        result = wrapper.predict(24)
        y_hat = result.point["y_hat"].to_numpy()
        y_lo = result.quantiles["y_lo"].to_numpy()  # type: ignore[index]
        y_hi = result.quantiles["y_hi"].to_numpy()  # type: ignore[index]
        assert np.all(y_lo <= y_hat + 1e-9)
        assert np.all(y_hat <= y_hi + 1e-9)

    def test_interval_width_equals_twice_q_hat(self) -> None:
        wrapper = _make_conformal_wrapper()
        result = wrapper.predict(10)
        width = (
            result.quantiles["y_hi"] - result.quantiles["y_lo"]  # type: ignore[index]
        ).to_numpy()
        q_hat = result.metadata["q_hat"]
        assert width == pytest.approx(np.full(10, 2 * q_hat), rel=1e-6)

    def test_supports_quantiles_is_true(self) -> None:
        wrapper = SplitConformalWrapper(NaiveForecaster(), alpha=0.1)
        assert wrapper.supports_quantiles is True

    def test_model_name_contains_alpha(self) -> None:
        wrapper = _make_conformal_wrapper(alpha=0.05)
        result = wrapper.predict(5)
        assert "0.05" in result.model_name

    def test_metadata_has_conformal_keys(self) -> None:
        wrapper = _make_conformal_wrapper()
        result = wrapper.predict(5)
        assert "q_hat" in result.metadata
        assert result.metadata["conformal_method"] == "split"

    def test_supports_exogenous_delegates(self) -> None:
        model = NaiveForecaster()
        wrapper = SplitConformalWrapper(model, alpha=0.1)
        assert wrapper.supports_exogenous == model.supports_exogenous


# ---------------------------------------------------------------------------
# Coverage metrics
# ---------------------------------------------------------------------------


class TestCoverageMetrics:
    def test_coverage_fraction_all_inside(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        assert coverage_fraction(y, y - 0.5, y + 0.5) == pytest.approx(1.0)

    def test_coverage_fraction_none_inside(self) -> None:
        y = np.array([10.0, 10.0, 10.0])
        lo = np.zeros(3)
        hi = np.ones(3)
        assert coverage_fraction(y, lo, hi) == pytest.approx(0.0)

    def test_coverage_fraction_half(self) -> None:
        y = np.array([0.5, 1.5])
        lo = np.zeros(2)
        hi = np.ones(2)
        assert coverage_fraction(y, lo, hi) == pytest.approx(0.5)

    def test_winkler_zero_for_zero_width_exact_hit(self) -> None:
        y = np.array([1.0])
        assert winkler_score(y, y, y, alpha=0.1) == pytest.approx(0.0)

    def test_winkler_penalises_miscoverage_high(self) -> None:
        y = np.array([5.0])
        lo = np.array([1.0])
        hi = np.array([2.0])
        # width=1, penalty_hi=(2/0.1)*3=60 → total=61
        assert winkler_score(y, lo, hi, alpha=0.1) == pytest.approx(61.0)

    def test_winkler_penalises_miscoverage_low(self) -> None:
        y = np.array([-1.0])
        lo = np.array([1.0])
        hi = np.array([3.0])
        # width=2, penalty_lo=(2/0.1)*2=40 → total=42
        assert winkler_score(y, lo, hi, alpha=0.1) == pytest.approx(42.0)

    def test_coverage_report_returns_all_keys(self) -> None:
        y = np.linspace(0.0, 1.0, 100)
        report = coverage_report(y, y - 0.1, y + 0.1, alpha=0.1, label="my_model")
        assert set(report.keys()) == {"label", "coverage", "mean_width", "winkler"}
        assert report["label"] == "my_model"
        assert report["coverage"] == pytest.approx(1.0)
        assert report["mean_width"] == pytest.approx(0.2)

    def test_rolling_coverage_correct_length(self) -> None:
        n, window = 500, 50
        y = np.ones(n)
        result = rolling_coverage(y, y - 0.5, y + 0.5, window=window)
        assert len(result) == n

    def test_rolling_coverage_all_inside_non_null(self) -> None:
        n, window = 200, 10
        y = np.ones(n)
        result = rolling_coverage(y, y - 1.0, y + 1.0, window=window)
        non_null = result.drop_nulls()
        assert len(non_null) > 0
        assert non_null.to_numpy() == pytest.approx(np.ones(len(non_null)))

    def test_rolling_coverage_accepts_numpy(self) -> None:
        y = np.random.default_rng(0).normal(0, 1, 100)
        result = rolling_coverage(y, y - 1.0, y + 1.0, window=20)
        assert isinstance(result, pl.Series)

    def test_rolling_coverage_accepts_polars_series(self) -> None:
        y = pl.Series(np.ones(100))
        lo = pl.Series(np.zeros(100))
        hi = pl.Series(np.full(100, 2.0))
        result = rolling_coverage(y, lo, hi, window=10)
        assert isinstance(result, pl.Series)


# ---------------------------------------------------------------------------
# Adaptive conformal update
# ---------------------------------------------------------------------------


class TestAdaptiveConformalUpdate:
    def test_decreases_when_miscovered(self) -> None:
        # y_true outside [0, 1] → error=1
        # update: alpha_t + gamma * (alpha_target - 1) → alpha DECREASES
        # (smaller alpha → wider intervals → more coverage next time)
        alpha_t = 0.1
        updated = adaptive_conformal_update(
            alpha_t=alpha_t, y_true=5.0, y_lo=0.0, y_hi=1.0,
            alpha_target=0.1, gamma=0.005,
        )
        assert updated < alpha_t

    def test_increases_when_covered(self) -> None:
        # y_true inside [0, 1] → error=0
        # update: alpha_t + gamma * (alpha_target - 0) → alpha INCREASES
        # (larger alpha → narrower intervals → less over-coverage)
        alpha_t = 0.05
        updated = adaptive_conformal_update(
            alpha_t=alpha_t, y_true=0.5, y_lo=0.0, y_hi=1.0,
            alpha_target=0.1, gamma=0.005,
        )
        assert updated > alpha_t

    def test_exact_update_value(self) -> None:
        # Verify the exact arithmetic: 0.1 + 0.005*(0.1 - 1) = 0.1 - 0.0045 = 0.0955
        result = adaptive_conformal_update(
            alpha_t=0.1, y_true=5.0, y_lo=0.0, y_hi=1.0,
            alpha_target=0.1, gamma=0.005,
        )
        assert result == pytest.approx(0.0955)

    def test_no_change_when_error_equals_target(self) -> None:
        # If error == alpha_target the update is zero
        result = adaptive_conformal_update(
            alpha_t=0.2, y_true=5.0, y_lo=0.0, y_hi=1.0,
            alpha_target=1.0, gamma=0.05,  # alpha_target=1 → alpha-1=0 when error=1
        )
        assert result == pytest.approx(0.2)
