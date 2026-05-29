"""Smoke tests for Sprint 5 foundation model adapters.

These tests verify:
  - fit() + predict() run end-to-end
  - point forecast has correct shape (horizon rows, timestamp + y_hat columns)
  - quantiles are returned where expected
  - no NaN in output

Chronos-tiny and TimesFM download small checkpoints from HuggingFace.
Moirai is skipped on platforms where uni2ts/jax cannot be imported.
TimeGPT is skipped when NIXTLA_API_KEY is not set.

All tests use a 2000-step synthetic hourly series.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from chronoforge.evaluation.latency import benchmark_inference

HORIZON = 24


def _synthetic_hourly(n: int = 2000, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    t = np.arange(n, dtype=float)
    y = 60 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 5, n)
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "y": y,
    })


SYNTH = _synthetic_hourly(2000)


# ---------------------------------------------------------------------------
# Chronos smoke tests (uses chronos-t5-tiny for speed, ~50MB)
# ---------------------------------------------------------------------------

class TestChronosSmoke:
    def _model(self):
        from chronoforge.models.chronos_adapter import ChronosForecaster
        return ChronosForecaster(model_id="amazon/chronos-t5-tiny", num_samples=20)

    def test_fit_predict_shape(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert len(result.point) == HORIZON
        assert "timestamp" in result.point.columns
        assert "y_hat" in result.point.columns

    def test_no_nan(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0
        assert not result.point["y_hat"].is_nan().any()

    def test_quantiles_returned(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert result.quantiles is not None
        assert len(result.quantiles) == HORIZON

    def test_model_name(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        assert "chronos" in m.predict(HORIZON).model_name.lower()

    def test_supports_flags(self) -> None:
        from chronoforge.models.chronos_adapter import ChronosForecaster
        m = ChronosForecaster()
        assert not m.supports_exogenous
        assert m.supports_quantiles

    def test_predict_before_fit_raises(self) -> None:
        from chronoforge.models.chronos_adapter import ChronosForecaster
        with pytest.raises(RuntimeError):
            ChronosForecaster().predict(HORIZON)


# ---------------------------------------------------------------------------
# TimesFM smoke tests (downloads ~200MB checkpoint)
# ---------------------------------------------------------------------------

class TestTimesFMSmoke:
    def _model(self):
        from chronoforge.models.timesfm_adapter import TimesFMForecaster
        return TimesFMForecaster(report_quantiles=[0.1, 0.5, 0.9])

    def test_fit_predict_shape(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_model_name(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        assert m.predict(HORIZON).model_name == "TimesFM"

    def test_supports_flags(self) -> None:
        from chronoforge.models.timesfm_adapter import TimesFMForecaster
        m = TimesFMForecaster()
        assert not m.supports_exogenous
        assert m.supports_quantiles

    def test_predict_before_fit_raises(self) -> None:
        from chronoforge.models.timesfm_adapter import TimesFMForecaster
        with pytest.raises(RuntimeError):
            TimesFMForecaster().predict(HORIZON)


# ---------------------------------------------------------------------------
# Moirai smoke tests (skipped on Windows / if uni2ts not importable)
# ---------------------------------------------------------------------------

def _moirai_available() -> bool:
    try:
        from uni2ts.model.moirai import MoiraiForecast  # noqa: PLC0415, F401
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _moirai_available(), reason="uni2ts/jax not available on this platform")
class TestMoiraiSmoke:
    def _model(self):
        from chronoforge.models.moirai_adapter import MoiraiForecaster
        return MoiraiForecaster(model_id="Salesforce/moirai-1.1-R-small", num_samples=20)

    def test_fit_predict_shape(self) -> None:
        m = self._model()
        m.fit(SYNTH, horizon=HORIZON)
        result = m.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        m = self._model()
        m.fit(SYNTH, horizon=HORIZON)
        result = m.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_quantiles_returned(self) -> None:
        m = self._model()
        m.fit(SYNTH, horizon=HORIZON)
        result = m.predict(HORIZON)
        assert result.quantiles is not None

    def test_supports_flags(self) -> None:
        from chronoforge.models.moirai_adapter import MoiraiForecaster
        m = MoiraiForecaster()
        assert m.supports_exogenous
        assert m.supports_quantiles


# ---------------------------------------------------------------------------
# TimeGPT smoke tests (skipped without API key)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not os.getenv("NIXTLA_API_KEY"), reason="NIXTLA_API_KEY not set")
class TestTimeGPTSmoke:
    def _model(self):
        from chronoforge.models.timegpt_adapter import TimeGPTForecaster
        return TimeGPTForecaster(level=[80])

    def test_fit_predict_shape(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        result = m.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_model_name(self) -> None:
        m = self._model()
        m.fit(SYNTH)
        assert m.predict(HORIZON).model_name == "TimeGPT"


# ---------------------------------------------------------------------------
# Latency benchmark utility test (no model download needed)
# ---------------------------------------------------------------------------

class TestLatencyBenchmark:
    def test_returns_expected_keys(self) -> None:
        """Benchmark a fast NaiveForecaster to validate the utility itself."""
        from chronoforge.models.naive import NaiveForecaster

        m = NaiveForecaster()
        m.fit(SYNTH)
        stats = benchmark_inference(m, horizon=HORIZON, n_runs=10, n_warmup=2)
        assert set(stats.keys()) == {"p50", "p95", "p99", "min", "max"}

    def test_p99_ge_p50(self) -> None:
        from chronoforge.models.naive import NaiveForecaster

        m = NaiveForecaster()
        m.fit(SYNTH)
        stats = benchmark_inference(m, horizon=HORIZON, n_runs=10, n_warmup=2)
        assert stats["p99"] >= stats["p50"]
        assert stats["max"] >= stats["p99"]
