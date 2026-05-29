"""PatchTST forecaster via neuralforecast.

PatchTST highlights
--------------------
* Patches the input time series into non-overlapping (or overlapping)
  segments, then applies a Vision-Transformer-style encoder.
* Excellent performance on univariate time series benchmarks (ETTh/ETTm).
* On energy price data: benefits from a large input window (512 h = 21 days).
* Pure encoder — no exogenous support in the neuralforecast implementation.

GPU memory footprint
--------------------
* input_size=512, patch_len=16: ~2 GB VRAM per batch of 64 on RTX 4070.
* Reduce patch_len or input_size if GPU OOM.

Optuna HPO
----------
* 20 trials by default.
* Search space: hidden_size, learning_rate, patch_len, stride.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import polars as pl

from chronoforge.models._nf_utils import (
    ACCELERATOR,
    PRECISION,
    parse_nf_forecast,
    to_nf_df,
)
from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)


class PatchTSTForecaster(BaseForecaster):
    """PatchTST forecaster.

    Parameters
    ----------
    input_size:
        Lookback window (hours).  512 = ~21 days.
    horizon:
        Forecast horizon.
    patch_len:
        Length of each patch in hours.
    stride:
        Stride between patches.
    encoder_layers:
        Number of Transformer encoder layers.
    hidden_size:
        Model hidden dimension.
    max_steps:
        Training steps.
    learning_rate:
        Initial learning rate.
    batch_size:
        Mini-batch size.
    gradient_clip_val:
        Gradient clipping.
    seed:
        Random seed.
    """

    def __init__(
        self,
        input_size: int = 512,
        horizon: int = 24,
        patch_len: int = 16,
        stride: int = 8,
        encoder_layers: int = 3,
        hidden_size: int = 128,
        max_steps: int = 300,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        gradient_clip_val: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.input_size = input_size
        self.horizon = horizon
        self.patch_len = patch_len
        self.stride = stride
        self.encoder_layers = encoder_layers
        self.hidden_size = hidden_size
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_clip_val = gradient_clip_val
        self.seed = seed
        self._nf = None
        self._last_ts = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from neuralforecast import NeuralForecast  # noqa: PLC0415
        from neuralforecast.models import PatchTST  # noqa: PLC0415

        train_pd = to_nf_df(train)
        self._last_ts = train["timestamp"].max()

        model_kwargs: dict[str, Any] = dict(
            input_size=self.input_size,
            h=self.horizon,
            patch_len=self.patch_len,
            stride=self.stride,
            encoder_layers=self.encoder_layers,
            hidden_size=self.hidden_size,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            max_steps=self.max_steps,
            scaler_type="robust",
            gradient_clip_val=self.gradient_clip_val,
            accelerator=ACCELERATOR,
            random_seed=self.seed,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        if ACCELERATOR == "gpu":
            model_kwargs["precision"] = PRECISION

        model = PatchTST(**model_kwargs)
        self._nf = NeuralForecast(models=[model], freq="h")
        log.info(
            "Fitting PatchTST (steps=%d, patch=%d, stride=%d, device=%s)…",
            self.max_steps, self.patch_len, self.stride, ACCELERATOR,
        )
        self._nf.fit(df=train_pd)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._nf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        if horizon != self.horizon:
            raise ValueError(
                f"PatchTSTForecaster was built with horizon={self.horizon}; "
                f"cannot predict horizon={horizon}."
            )
        t0 = time.perf_counter()
        preds = self._nf.predict()
        model_col = [c for c in preds.columns if c not in ("unique_id", "ds")][0]
        point = parse_nf_forecast(preds, model_col, self._last_ts, horizon)
        return ForecastResult(
            point=point,
            quantiles=None,
            model_name="PatchTST",
            elapsed_sec=time.perf_counter() - t0,
            metadata={"accelerator": ACCELERATOR},
        )

    @property
    def supports_exogenous(self) -> bool:
        return False

    @property
    def supports_quantiles(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Optuna HPO
    # ------------------------------------------------------------------

    def tune(
        self,
        train: pl.DataFrame,
        n_trials: int = 20,
        timeout: int = 3600,
        horizon: int = 24,
        n_origins: int = 3,
    ) -> dict[str, Any]:
        """Run Optuna HPO minimising walk-forward MASE (20 trials default)."""
        import optuna  # noqa: PLC0415

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from chronoforge.evaluation.splitter import walk_forward_mase  # noqa: PLC0415

        def objective(trial: "optuna.Trial") -> float:  # type: ignore[name-defined]
            params: dict[str, Any] = {
                "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
                "learning_rate": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
                "patch_len": trial.suggest_categorical("patch_len", [8, 16, 32]),
                "stride": trial.suggest_categorical("stride", [4, 8, 16]),
                "encoder_layers": trial.suggest_int("encoder_layers", 2, 4),
            }
            candidate = PatchTSTForecaster(
                input_size=self.input_size,
                horizon=horizon,
                max_steps=min(self.max_steps, 30),  # cheap trials
                **params,
            )
            return walk_forward_mase(candidate, train, n_origins=n_origins, horizon=horizon)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
        log.info("PatchTST Optuna best: %s  (MASE=%.4f)", study.best_params, study.best_value)
        return study.best_params
