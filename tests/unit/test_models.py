"""Unit tests for Sprint 3 model components.

All tests use synthetic in-memory data — no network, no MLflow, no files.
StatsForecast and mlforecast are imported lazily inside each model class,
so these tests exercise the interface contract without requiring a
running tracking server.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from chronoforge.evaluation.splitter import (
    mase,
    pinball_loss,
    rmse,
    smape,
    walk_forward_mase,
    walk_forward_splits,
)
from chronoforge.models.base import BaseForecaster, ForecastResult
from chronoforge.models.naive import NaiveForecaster, SeasonalNaiveForecaster


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hourly_series(n: int = 500, seed: int = 42) -> pl.DataFrame:
    """Synthetic hourly price series with daily seasonality."""
    rng = np.random.default_rng(seed)
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    t = np.arange(n, dtype=float)
    y = 60 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 5, n)
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "y": y,
    })


# ---------------------------------------------------------------------------
# BaseForecaster interface
# ---------------------------------------------------------------------------

class TestBaseForecasterInterface:
    """Verify that BaseForecaster enforces its contract."""

    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            BaseForecaster()  # type: ignore[abstract]

    def test_forecast_result_fields(self) -> None:
        df = pl.DataFrame({"timestamp": [datetime(2024, 1, 1)], "y_hat": [50.0]})
        result = ForecastResult(
            point=df,
            quantiles=None,
            model_name="test",
            elapsed_sec=0.01,
        )
        assert result.model_name == "test"
        assert result.quantiles is None
        assert isinstance(result.metadata, dict)


# ---------------------------------------------------------------------------
# NaiveForecaster
# ---------------------------------------------------------------------------

class TestNaiveForecaster:
    def test_predict_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            NaiveForecaster().predict(24)

    def test_predict_returns_correct_horizon(self) -> None:
        model = NaiveForecaster()
        model.fit(_hourly_series(200))
        result = model.predict(24)
        assert len(result.point) == 24

    def test_all_yhats_equal_last_value(self) -> None:
        series = _hourly_series(200)
        model = NaiveForecaster()
        model.fit(series)
        result = model.predict(12)
        last_y = series["y"].tail(1).item()
        assert all(abs(v - last_y) < 1e-9 for v in result.point["y_hat"].to_list())

    def test_no_quantiles(self) -> None:
        model = NaiveForecaster()
        model.fit(_hourly_series(100))
        assert model.predict(5).quantiles is None

    def test_supports_flags(self) -> None:
        m = NaiveForecaster()
        assert not m.supports_exogenous
        assert not m.supports_quantiles

    def test_timestamps_are_hourly(self) -> None:
        model = NaiveForecaster()
        model.fit(_hourly_series(48))
        result = model.predict(5)
        ts = result.point["timestamp"].to_list()
        diffs = [(ts[i + 1] - ts[i]).total_seconds() for i in range(len(ts) - 1)]
        assert all(d == 3600.0 for d in diffs)


# ---------------------------------------------------------------------------
# SeasonalNaiveForecaster
# ---------------------------------------------------------------------------

class TestSeasonalNaiveForecaster:
    def test_invalid_period(self) -> None:
        with pytest.raises(ValueError):
            SeasonalNaiveForecaster(period=0)

    def test_predict_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            SeasonalNaiveForecaster().predict(24)

    def test_horizon_length(self) -> None:
        model = SeasonalNaiveForecaster(period=24)
        model.fit(_hourly_series(300))
        assert len(model.predict(24).point) == 24

    def test_values_repeat_last_season(self) -> None:
        """y_hat[h] should equal y[last_period_start + h] for h in period."""
        series = _hourly_series(300)
        model = SeasonalNaiveForecaster(period=24)
        model.fit(series)
        result = model.predict(24)
        expected = series["y"].tail(24).to_list()
        actual = result.point["y_hat"].to_list()
        for e, a in zip(expected, actual):
            assert abs(e - a) < 1e-9

    def test_weekly_period(self) -> None:
        model = SeasonalNaiveForecaster(period=168)
        series = _hourly_series(500)
        model.fit(series)
        assert len(model.predict(48).point) == 48


# ---------------------------------------------------------------------------
# Walk-forward splitter
# ---------------------------------------------------------------------------

class TestWalkForwardSplits:
    def test_no_overlap(self) -> None:
        df = _hourly_series(500)
        for train, test in walk_forward_splits(df, n_origins=3, horizon=24):
            train_end = train["timestamp"].max()
            test_start = test["timestamp"].min()
            assert train_end < test_start

    def test_test_length_leq_horizon(self) -> None:
        df = _hourly_series(500)
        for _, test in walk_forward_splits(df, n_origins=3, horizon=24):
            assert len(test) <= 24

    def test_n_origins_respected(self) -> None:
        df = _hourly_series(500)
        splits = list(walk_forward_splits(df, n_origins=4, horizon=24))
        assert len(splits) == 4


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_mase_perfect_forecast(self) -> None:
        y = np.array([10.0, 20.0, 30.0, 40.0])
        assert mase(y, y, np.arange(100, dtype=float)) == pytest.approx(0.0)

    def test_mase_worse_than_naive(self) -> None:
        rng = np.random.default_rng(0)
        y_train = rng.normal(50, 10, 200)
        y_true = np.array([55.0, 60.0, 65.0])
        y_pred = np.array([100.0, 100.0, 100.0])  # very bad
        assert mase(y_true, y_pred, y_train) > 1.0

    def test_smape_range(self) -> None:
        y = np.array([10.0, 20.0, 30.0])
        p = np.array([12.0, 18.0, 35.0])
        val = smape(y, p)
        assert 0.0 <= val <= 200.0

    def test_rmse_nonneg(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([1.5, 2.5, 2.5])
        assert rmse(y, p) >= 0.0

    def test_pinball_at_median(self) -> None:
        y = np.array([10.0, 20.0, 30.0])
        p = y + 1.0
        loss = pinball_loss(y, p, q=0.5)
        assert loss == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Walk-forward MASE (integration, models only, no external deps)
# ---------------------------------------------------------------------------

class TestWalkForwardMase:
    def test_naive_cv_finite(self) -> None:
        df = _hourly_series(400)
        model = NaiveForecaster()
        score = walk_forward_mase(model, df, n_origins=3, horizon=24)
        assert np.isfinite(score)
        assert score >= 0.0

    def test_snaive24_beats_naive_on_seasonal_data(self) -> None:
        """SeasonalNaive_24 should have lower MASE than Naive on seasonal series."""
        df = _hourly_series(500)
        naive_score = walk_forward_mase(NaiveForecaster(), df, n_origins=3, horizon=24)
        snaive_score = walk_forward_mase(SeasonalNaiveForecaster(24), df, n_origins=3, horizon=24)
        assert snaive_score < naive_score
