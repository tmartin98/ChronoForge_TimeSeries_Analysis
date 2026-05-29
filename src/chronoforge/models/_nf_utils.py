"""Shared utilities for neuralforecast-based model adapters.

All DL models (N-BEATS, NHITS, TFT, PatchTST) share the same
Polars → pandas conversion and result parsing logic.

Device selection
----------------
We detect CUDA at import time and expose ``ACCELERATOR`` ("gpu" or "cpu").
All neuralforecast models accept an ``accelerator`` kwarg.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import polars as pl

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

try:
    import torch  # noqa: PLC0415

    _CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    _CUDA_AVAILABLE = False

ACCELERATOR: str = "gpu" if _CUDA_AVAILABLE else "cpu"
PRECISION: str = "bf16-mixed" if _CUDA_AVAILABLE else "32-true"

log.info("DL accelerator: %s  precision: %s", ACCELERATOR, PRECISION)


# ---------------------------------------------------------------------------
# DataFrame conversion helpers
# ---------------------------------------------------------------------------

_UNIQUE_ID = "series_0"


def to_nf_df(df: pl.DataFrame, target_col: str = "y") -> "pd.DataFrame":  # type: ignore[name-defined]
    """Convert a Polars train DataFrame to the neuralforecast long format.

    Required columns: ``unique_id``, ``ds``, ``y``.
    Additional columns are kept as-is (used as exogenous by TFT/NHITS).
    """
    import pandas as pd  # noqa: PLC0415

    pdf = df.to_pandas()
    renames = {"timestamp": "ds"}
    if target_col != "y":
        renames[target_col] = "y"
    pdf = pdf.rename(columns=renames)

    if "unique_id" not in pdf.columns:
        pdf["unique_id"] = _UNIQUE_ID

    # neuralforecast requires timezone-naive datetime
    pdf["ds"] = pd.to_datetime(pdf["ds"]).dt.tz_localize(None)

    cols = ["unique_id", "ds", "y"] + [
        c for c in pdf.columns if c not in ("unique_id", "ds", "y")
    ]
    return pdf[cols]


def parse_nf_forecast(
    preds: "pd.DataFrame",  # type: ignore[name-defined]
    model_col: str,
    last_ts,
    horizon: int,
) -> pl.DataFrame:
    """Extract point forecast column from neuralforecast predict() output."""
    from datetime import timedelta  # noqa: PLC0415

    timestamps = [last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]
    y_hats = preds[model_col].tolist()[:horizon]
    return pl.DataFrame({"timestamp": timestamps, "y_hat": y_hats})


def parse_nf_quantiles(
    preds: "pd.DataFrame",  # type: ignore[name-defined]
    q_cols: dict[str, float],  # {"colname": q_value}
    last_ts,
    horizon: int,
) -> pl.DataFrame:
    """Build a quantile DataFrame from neuralforecast predict() output."""
    timestamps = [last_ts + timedelta(hours=h) for h in range(1, horizon + 1)]
    data: dict[str, list] = {"timestamp": timestamps}
    for col, q in q_cols.items():
        key = f"q_{q:.2f}"
        data[key] = preds[col].tolist()[:horizon]
    return pl.DataFrame(data)
