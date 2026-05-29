"""TimesFM foundation model adapter (Google, zero-shot).

Zero-shot univariate forecaster backed by google/timesfm-1.0-200m-pytorch.
Quantile forecasts come natively from the model's probabilistic output.

Weights are downloaded from HuggingFace on first ``fit()`` call and cached
in ``~/.cache/huggingface/``.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

import numpy as np
import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)

# Default quantile levels produced by TimesFM 1.x
_DEFAULT_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# Small checkpoint for unit tests; production uses 200m
_DEFAULT_MODEL_ID = "google/timesfm-1.0-200m-pytorch"


class TimesFMForecaster(BaseForecaster):
    """Zero-shot forecaster using Google TimesFM (PyTorch backend).

    Parameters
    ----------
    model_id:
        HuggingFace repo for the pytorch checkpoint.
    context_len:
        Maximum context length (up to 512 for the 200m model).
    report_quantiles:
        Subset of ``_DEFAULT_QUANTILE_LEVELS`` to surface in ForecastResult.
    """

    def __init__(
        self,
        model_id: str = _DEFAULT_MODEL_ID,
        context_len: int = 512,
        report_quantiles: list[float] | None = None,
    ) -> None:
        self.model_id = model_id
        self.context_len = context_len
        self.report_quantiles = report_quantiles if report_quantiles is not None else [0.1, 0.5, 0.9]

        self._model = None
        self._history: np.ndarray | None = None
        self._last_ts = None

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        """Store context window; download model weights on first call."""
        try:
            import timesfm  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "timesfm is required. Run: uv add timesfm"
            ) from exc

        try:
            import torch  # noqa: PLC0415
            backend = "gpu" if torch.cuda.is_available() else "cpu"
        except ImportError:
            backend = "cpu"

        log.info("Loading TimesFM %s on backend=%s …", self.model_id, backend)
        self._model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend=backend,
                per_core_batch_size=32,
                context_len=self.context_len,
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                version="torch",
                huggingface_repo_id=self.model_id,
            ),
        )
        self._history = train["y"].to_numpy()[-self.context_len:]
        self._last_ts = train["timestamp"][-1]

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._model is None or self._history is None:
            raise RuntimeError("Call fit() before predict().")

        t0 = time.perf_counter()
        # mean_fcst: (1, model_horizon), full_fcst: (1, model_horizon, 1+n_quantiles)
        mean_fcst, full_fcst = self._model.forecast(
            inputs=[self._history],
            freq=[0],  # 0 = high frequency (hourly)
        )
        elapsed = time.perf_counter() - t0

        # Slice to requested horizon
        point_vals = mean_fcst[0, :horizon].tolist()
        timestamps = [self._last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]

        point = pl.DataFrame({"timestamp": timestamps, "y_hat": point_vals})

        # full_fcst[:, :, 0] is mean, [:, :, 1:] are quantiles
        q_data: dict[str, list] = {"timestamp": timestamps}
        model_quantiles = _DEFAULT_QUANTILE_LEVELS
        for q in self.report_quantiles:
            if q in model_quantiles:
                idx = model_quantiles.index(q) + 1  # +1 because dim 0 is mean
                q_data[f"q_{q:.2f}"] = full_fcst[0, :horizon, idx].tolist()
        quantiles = pl.DataFrame(q_data) if len(q_data) > 1 else None

        return ForecastResult(
            point=point,
            quantiles=quantiles,
            model_name="TimesFM",
            elapsed_sec=elapsed,
            metadata={"model_id": self.model_id, "backend": "gpu" if self._model else "cpu"},
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return True
