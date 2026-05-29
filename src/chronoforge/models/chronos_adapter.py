"""Chronos foundation model adapter (Amazon, zero-shot).

Zero-shot univariate forecaster backed by amazon/chronos-t5-*.
Quantile forecasts are derived from Monte-Carlo samples.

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


class ChronosForecaster(BaseForecaster):
    """Zero-shot forecaster using a Chronos T5 checkpoint.

    Parameters
    ----------
    model_id:
        HuggingFace model repo, e.g. ``"amazon/chronos-t5-small"``.
    context_len:
        Maximum number of historical steps fed into the model.
    num_samples:
        Number of Monte-Carlo samples for quantile estimation.
    quantile_levels:
        Quantile levels to report (from the ``num_samples`` draws).
    """

    def __init__(
        self,
        model_id: str = "amazon/chronos-t5-small",
        context_len: int = 512,
        num_samples: int = 100,
        quantile_levels: list[float] | None = None,
    ) -> None:
        self.model_id = model_id
        self.context_len = context_len
        self.num_samples = num_samples
        self.quantile_levels = quantile_levels if quantile_levels is not None else [0.1, 0.5, 0.9]

        self._pipeline = None
        self._history: np.ndarray | None = None
        self._last_ts = None

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        """Store context window; download model weights on first call."""
        try:
            import torch
            from chronos import ChronosPipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "chronos-forecasting is required. "
                "Run: uv add chronos-forecasting"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        log.info("Loading Chronos %s on %s (dtype=%s)…", self.model_id, device, dtype)
        self._pipeline = ChronosPipeline.from_pretrained(
            self.model_id, device_map=device, torch_dtype=dtype
        )
        self._history = train["y"].to_numpy()[-self.context_len:]
        self._last_ts = train["timestamp"][-1]

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._pipeline is None or self._history is None:
            raise RuntimeError("Call fit() before predict().")

        import torch  # noqa: PLC0415

        ctx = torch.tensor(self._history, dtype=torch.float32)
        t0 = time.perf_counter()
        # forecast shape: (1, num_samples, horizon)  [Chronos 2.x: positional inputs]
        forecast = self._pipeline.predict(
            ctx,
            prediction_length=horizon,
            num_samples=self.num_samples,
            limit_prediction_length=False,
        )
        elapsed = time.perf_counter() - t0

        samples = forecast[0].numpy()  # (num_samples, horizon)
        median = np.median(samples, axis=0)

        timestamps = [self._last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]

        point = pl.DataFrame({"timestamp": timestamps, "y_hat": median.tolist()})

        q_arrays = np.quantile(samples, self.quantile_levels, axis=0)
        q_data: dict[str, list] = {"timestamp": timestamps}
        for level, vals in zip(self.quantile_levels, q_arrays):
            q_data[f"q_{level:.2f}"] = vals.tolist()
        quantiles = pl.DataFrame(q_data)

        return ForecastResult(
            point=point,
            quantiles=quantiles,
            model_name=f"Chronos-{self.model_id.split('/')[-1]}",
            elapsed_sec=elapsed,
            metadata={"num_samples": self.num_samples, "model_id": self.model_id},
        )

    @property
    def supports_exogenous(self) -> bool:
        return False  # univariate only

    @property
    def supports_quantiles(self) -> bool:
        return True
