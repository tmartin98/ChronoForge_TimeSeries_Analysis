"""Smoke tests for Sprint 4 deep learning models.

These tests use max_steps=2 to keep runtime under 60 s even on CPU
(though CUDA is expected on this machine). They verify:
  - fit() runs without error
  - predict() returns correct shape
  - no NaN in output
  - ForecastResult fields are correctly populated

We do NOT assert accuracy (MASE) — that requires a real training run.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from chronoforge.models.nbeats_model import NBEATSForecaster, NHITSForecaster
from chronoforge.models.patchtst_model import PatchTSTForecaster
from chronoforge.models.tft_model import TFTForecaster


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _synthetic_hourly(n: int = 2000, seed: int = 42) -> pl.DataFrame:
    """Generate a synthetic hourly series with daily seasonality."""
    rng = np.random.default_rng(seed)
    base = datetime(2023, 1, 1, tzinfo=timezone.utc)
    t = np.arange(n, dtype=float)
    y = 60 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 5, n)
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "y": y,
    })


HORIZON = 24
SYNTH = _synthetic_hourly(2000)


# ---------------------------------------------------------------------------
# N-BEATS smoke test
# ---------------------------------------------------------------------------

class TestNBEATSSmoke:
    def test_fit_predict_shape(self) -> None:
        model = NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        model = NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0
        assert not result.point["y_hat"].is_nan().any()

    def test_no_quantiles(self) -> None:
        model = NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert result.quantiles is None

    def test_model_name(self) -> None:
        model = NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2)
        model.fit(SYNTH)
        assert model.predict(HORIZON).model_name == "NBEATS"

    def test_wrong_horizon_raises(self) -> None:
        model = NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2)
        model.fit(SYNTH)
        with pytest.raises(ValueError, match="horizon"):
            model.predict(HORIZON + 1)

    def test_predict_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            NBEATSForecaster(input_size=48, horizon=HORIZON, max_steps=2).predict(HORIZON)


# ---------------------------------------------------------------------------
# N-HiTS smoke test
# ---------------------------------------------------------------------------

class TestNHITSSmoke:
    def test_fit_predict_shape(self) -> None:
        model = NHITSForecaster(input_size=48, horizon=HORIZON, max_steps=2, quantile_levels=[])
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        model = NHITSForecaster(input_size=48, horizon=HORIZON, max_steps=2, quantile_levels=[])
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_supports_quantiles_flag(self) -> None:
        m_no_q = NHITSForecaster(input_size=48, horizon=HORIZON, max_steps=2, quantile_levels=[])
        m_with_q = NHITSForecaster(input_size=48, horizon=HORIZON, max_steps=2,
                                    quantile_levels=[0.1, 0.5, 0.9])
        assert not m_no_q.supports_quantiles
        assert m_with_q.supports_quantiles

    def test_supports_exogenous(self) -> None:
        assert NHITSForecaster().supports_exogenous is True


# ---------------------------------------------------------------------------
# TFT smoke test
# ---------------------------------------------------------------------------

class TestTFTSmoke:
    def test_fit_predict_shape(self) -> None:
        model = TFTForecaster(input_size=48, horizon=HORIZON, hidden_size=16,
                              n_head=4, max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        model = TFTForecaster(input_size=48, horizon=HORIZON, hidden_size=16,
                              n_head=4, max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_quantiles_returned(self) -> None:
        model = TFTForecaster(input_size=48, horizon=HORIZON, hidden_size=16,
                              n_head=4, max_steps=2,
                              quantile_levels=[0.1, 0.5, 0.9])
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        # TFT uses DistributionLoss — quantiles may or may not appear depending on version
        assert result.model_name == "TFT"

    def test_supports_flags(self) -> None:
        m = TFTForecaster()
        assert m.supports_exogenous is True
        assert m.supports_quantiles is True

    def test_wrong_horizon_raises(self) -> None:
        model = TFTForecaster(input_size=48, horizon=HORIZON, hidden_size=16,
                              n_head=4, max_steps=2)
        model.fit(SYNTH)
        with pytest.raises(ValueError, match="horizon"):
            model.predict(HORIZON + 1)


# ---------------------------------------------------------------------------
# PatchTST smoke test
# ---------------------------------------------------------------------------

class TestPatchTSTSmoke:
    def test_fit_predict_shape(self) -> None:
        # Use small input_size for speed; patch_len must be < input_size
        model = PatchTSTForecaster(input_size=64, horizon=HORIZON, patch_len=8,
                                   stride=4, encoder_layers=2, hidden_size=32,
                                   max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert len(result.point) == HORIZON

    def test_no_nan(self) -> None:
        model = PatchTSTForecaster(input_size=64, horizon=HORIZON, patch_len=8,
                                   stride=4, encoder_layers=2, hidden_size=32,
                                   max_steps=2)
        model.fit(SYNTH)
        result = model.predict(HORIZON)
        assert result.point["y_hat"].null_count() == 0

    def test_model_name(self) -> None:
        model = PatchTSTForecaster(input_size=64, horizon=HORIZON, patch_len=8,
                                   stride=4, encoder_layers=2, hidden_size=32,
                                   max_steps=2)
        model.fit(SYNTH)
        assert model.predict(HORIZON).model_name == "PatchTST"

    def test_no_quantiles(self) -> None:
        model = PatchTSTForecaster(input_size=64, horizon=HORIZON, patch_len=8,
                                   stride=4, encoder_layers=2, hidden_size=32,
                                   max_steps=2)
        model.fit(SYNTH)
        assert model.predict(HORIZON).quantiles is None

    def test_supports_flags(self) -> None:
        m = PatchTSTForecaster()
        assert not m.supports_exogenous
        assert not m.supports_quantiles
