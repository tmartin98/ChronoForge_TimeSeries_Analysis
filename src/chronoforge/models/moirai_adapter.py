"""Moirai foundation model adapter (Salesforce, zero-shot).

Zero-shot multivariate-capable forecaster backed by Salesforce/moirai-1.1-R-*.
Supports exogenous features (``feat_dynamic_real``).

⚠️  Windows note: Moirai's dependency chain requires ``jax`` native binaries
which are not available on Windows without WSL2.  The import is deferred to
``fit()`` so the module can be imported safely everywhere; a clear
``ImportError`` is raised at runtime if the environment is not ready.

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


class MoiraiForecaster(BaseForecaster):
    """Zero-shot forecaster using Salesforce Moirai (uni2ts).

    Parameters
    ----------
    model_id:
        HuggingFace repo, e.g. ``"Salesforce/moirai-1.1-R-small"``.
    context_len:
        Number of historical steps used as context.
    num_samples:
        Monte-Carlo samples for quantile estimation.
    patch_size:
        Patch size passed to ``MoiraiForecast``; ``"auto"`` lets the model
        choose based on the series frequency.
    quantile_levels:
        Quantile levels derived from the posterior samples.
    """

    def __init__(
        self,
        model_id: str = "Salesforce/moirai-1.1-R-small",
        context_len: int = 512,
        num_samples: int = 100,
        patch_size: str | int = "auto",
        quantile_levels: list[float] | None = None,
    ) -> None:
        self.model_id = model_id
        self.context_len = context_len
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.quantile_levels = quantile_levels if quantile_levels is not None else [0.1, 0.5, 0.9]

        self._predictor = None
        self._history: np.ndarray | None = None
        self._exog_history: np.ndarray | None = None
        self._horizon: int | None = None
        self._last_ts = None

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        """Build predictor; download model weights on first call."""
        try:
            from uni2ts.model.moirai import MoiraiForecast, MoiraiModule  # noqa: PLC0415
        except (ImportError, ModuleNotFoundError) as exc:
            raise ImportError(
                "Moirai requires uni2ts with jax/jaxlib native binaries. "
                "On Windows, use WSL2 or Docker. "
                "Install: uv pip install uni2ts jax[cpu] jaxlib jaxtyping gluonts lightning --no-deps"
            ) from exc

        exog_cols = [c for c in train.columns if c not in ("timestamp", "y")]
        feat_dim = len(exog_cols)

        log.info(
            "Loading Moirai %s (context=%d, feat_dynamic=%d)…",
            self.model_id, self.context_len, feat_dim,
        )
        module = MoiraiModule.from_pretrained(self.model_id)
        self._moirai_model = MoiraiForecast(
            module=module,
            prediction_length=kwargs.get("horizon", 24),
            context_length=self.context_len,
            patch_size=self.patch_size,
            num_samples=self.num_samples,
            target_dim=1,
            feat_dynamic_real_dim=feat_dim,
            past_feat_dynamic_real_dim=0,
        )
        self._predictor = self._moirai_model.create_predictor(batch_size=32)
        self._history = train["y"].to_numpy()[-self.context_len:]
        if exog_cols:
            self._exog_history = train[exog_cols].to_numpy()[-self.context_len:].T
        self._last_ts = train["timestamp"][-1]

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._predictor is None or self._history is None:
            raise RuntimeError("Call fit() before predict().")

        import pandas as pd  # noqa: PLC0415
        from gluonts.dataset.pandas import PandasDataset  # noqa: PLC0415

        start = pd.Period(self._last_ts - timedelta(hours=len(self._history) - 1), freq="h")
        entry: dict = {
            "start": start,
            "target": self._history,
        }
        if self._exog_history is not None:
            entry["feat_dynamic_real"] = self._exog_history

        dataset = PandasDataset.from_iterable([entry])

        t0 = time.perf_counter()
        forecasts = list(self._predictor.predict(dataset))
        elapsed = time.perf_counter() - t0

        # forecasts[0].samples: (num_samples, horizon)
        samples = forecasts[0].samples
        median = np.median(samples, axis=0)

        timestamps = [self._last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]
        point = pl.DataFrame({"timestamp": timestamps, "y_hat": median[:horizon].tolist()})

        q_arrays = np.quantile(samples, self.quantile_levels, axis=0)
        q_data: dict[str, list] = {"timestamp": timestamps}
        for level, vals in zip(self.quantile_levels, q_arrays):
            q_data[f"q_{level:.2f}"] = vals[:horizon].tolist()
        quantiles = pl.DataFrame(q_data)

        return ForecastResult(
            point=point,
            quantiles=quantiles,
            model_name=f"Moirai-{self.model_id.split('/')[-1]}",
            elapsed_sec=elapsed,
            metadata={"num_samples": self.num_samples, "model_id": self.model_id},
        )

    @property
    def supports_exogenous(self) -> bool:
        return True

    @property
    def supports_quantiles(self) -> bool:
        return True
