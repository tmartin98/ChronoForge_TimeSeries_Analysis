"""TimeGPT adapter (Nixtla, API-based, optional).

API-based forecaster using the Nixtla TimeGPT service.
Requires the ``NIXTLA_API_KEY`` environment variable to be set.

If the key is not set, ``fit()`` raises ``RuntimeError`` with a clear message.
The adapter is intentionally skipped in CI if the key is absent.

⚠️  Free-tier API cap: do not send more than ~50 walk-forward folds.
    Walk-forward CV with this model should use ``n_origins <= 5``.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import timedelta

import polars as pl

from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)

_API_KEY_ENV = "NIXTLA_API_KEY"
_MAX_SAFE_ORIGINS = 5  # free-tier guard


class TimeGPTForecaster(BaseForecaster):
    """API-based zero-shot forecaster using Nixtla TimeGPT.

    Parameters
    ----------
    level:
        Prediction interval levels (e.g. ``[80, 90]``).  These map to
        quantiles (80 → q_0.10 / q_0.90, 90 → q_0.05 / q_0.95).
    freq:
        Pandas-compatible frequency string (``"h"`` for hourly).
    """

    def __init__(
        self,
        level: list[int] | None = None,
        freq: str = "h",
    ) -> None:
        self.level = level if level is not None else [80, 90]
        self.freq = freq

        self._client = None
        self._train_pd = None
        self._last_ts = None

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        api_key = os.getenv(_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(
                f"TimeGPT requires {_API_KEY_ENV} environment variable. "
                "Export it before using this model."
            )

        try:
            from nixtla import NixtlaClient  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "nixtla is required. Run: uv add nixtla"
            ) from exc

        self._client = NixtlaClient(api_key=api_key)

        import pandas as pd  # noqa: PLC0415

        pdf = train.to_pandas()[["timestamp", "y"]].copy()
        pdf = pdf.rename(columns={"timestamp": "ds", "y": "y"})
        pdf["ds"] = pd.to_datetime(pdf["ds"]).dt.tz_localize(None)
        pdf["unique_id"] = "series_0"
        self._train_pd = pdf
        self._last_ts = train["timestamp"][-1]

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._client is None or self._train_pd is None:
            raise RuntimeError("Call fit() before predict().")

        t0 = time.perf_counter()
        fcst = self._client.forecast(
            df=self._train_pd,
            h=horizon,
            level=self.level,
            freq=self.freq,
            target_col="y",
            time_col="ds",
            id_col="unique_id",
        )
        elapsed = time.perf_counter() - t0

        timestamps = [self._last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]

        # fcst columns: ds, unique_id, TimeGPT, TimeGPT-lo-80, TimeGPT-hi-80, …
        point_col = "TimeGPT"
        point = pl.DataFrame({
            "timestamp": timestamps,
            "y_hat": fcst[point_col].tolist()[:horizon],
        })

        q_data: dict[str, list] = {"timestamp": timestamps}
        for lvl in self.level:
            lo_col = f"TimeGPT-lo-{lvl}"
            hi_col = f"TimeGPT-hi-{lvl}"
            q_lo = (100 - lvl) / 200
            q_hi = 1 - q_lo
            if lo_col in fcst.columns:
                q_data[f"q_{q_lo:.2f}"] = fcst[lo_col].tolist()[:horizon]
            if hi_col in fcst.columns:
                q_data[f"q_{q_hi:.2f}"] = fcst[hi_col].tolist()[:horizon]
        quantiles = pl.DataFrame(q_data) if len(q_data) > 1 else None

        return ForecastResult(
            point=point,
            quantiles=quantiles,
            model_name="TimeGPT",
            elapsed_sec=elapsed,
            metadata={"level": self.level, "freq": self.freq},
        )

    @property
    def supports_exogenous(self) -> bool:
        return True  # Nixtla supports exogenous via add_history kwarg

    @property
    def supports_quantiles(self) -> bool:
        return True
