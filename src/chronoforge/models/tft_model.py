"""Temporal Fusion Transformer (TFT) forecaster via neuralforecast.

TFT highlights
--------------
* Best-in-class interpretability: multi-head attention weights show which
  historical lags / exogenous inputs drive each forecast step.
* Accepts both future exogenous (``futr_exog_list``) and historical
  exogenous (``hist_exog_list``).
* Distribution loss → calibrated prediction intervals out-of-the-box.

GPU notes
---------
* On RTX 4070, bf16-mixed precision gives ~1.5× speedup over fp32.
* batch_size=64 fits comfortably in 12 GB VRAM.
* Reduce to batch_size=32 + hidden_size=64 if OOM.

Training time (rough estimates)
--------------------------------
* CPU only:   ~8 h for max_steps=300.
* RTX 4070:   ~15 min for max_steps=300.
"""

from __future__ import annotations

import logging
import time

import polars as pl

from chronoforge.models._nf_utils import (
    ACCELERATOR,
    PRECISION,
    parse_nf_forecast,
    parse_nf_quantiles,
    to_nf_df,
)
from chronoforge.models.base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)


class TFTForecaster(BaseForecaster):
    """Temporal Fusion Transformer forecaster.

    Parameters
    ----------
    input_size:
        Historical lookback window (hours).
    horizon:
        Forecast horizon.
    hidden_size:
        TFT hidden state size.  128 is a good default; try 64 if OOM.
    n_head:
        Number of attention heads.  Must divide ``hidden_size``.
    max_steps:
        Training steps.  Use 5 for smoke tests, 300+ for real training.
    learning_rate:
        Initial LR.  TFT is sensitive — keep between 5e-4 and 5e-3.
    batch_size:
        Mini-batch size.  Reduce to 32 on memory-constrained GPUs.
    dropout:
        Dropout probability for regularisation.
    futr_exog_list:
        Future-known exogenous columns (e.g. calendar features, forecasted weather).
    hist_exog_list:
        Historical-only exogenous columns (e.g. rolling statistics).
    quantile_levels:
        Quantile levels for prediction intervals.
    early_stop_patience:
        Stop training if val loss doesn't improve for this many checks.
        Set to -1 to disable.
    gradient_clip_val:
        Gradient clipping to prevent NaN loss during training.
    seed:
        Random seed for reproducibility (best-effort — PyTorch non-determinism).
    """

    def __init__(
        self,
        input_size: int = 168,
        horizon: int = 24,
        hidden_size: int = 128,
        n_head: int = 4,
        max_steps: int = 300,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        dropout: float = 0.1,
        futr_exog_list: list[str] | None = None,
        hist_exog_list: list[str] | None = None,
        quantile_levels: list[float] | None = None,
        early_stop_patience: int = 10,
        gradient_clip_val: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.input_size = input_size
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.n_head = n_head
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.dropout = dropout
        self.futr_exog_list = futr_exog_list or []
        self.hist_exog_list = hist_exog_list or []
        self.quantile_levels = quantile_levels if quantile_levels is not None else [0.1, 0.5, 0.9]
        self.early_stop_patience = early_stop_patience
        self.gradient_clip_val = gradient_clip_val
        self.seed = seed
        self._nf = None
        self._last_ts = None

    # ------------------------------------------------------------------

    def fit(self, train: pl.DataFrame, **kwargs) -> None:
        from neuralforecast import NeuralForecast  # noqa: PLC0415
        from neuralforecast.losses.pytorch import DistributionLoss  # noqa: PLC0415
        from neuralforecast.models import TFT  # noqa: PLC0415

        train_pd = to_nf_df(train)
        self._last_ts = train["timestamp"].max()

        # Prediction interval levels as integers (e.g. [10, 50, 90])
        levels = [int(q * 100) for q in self.quantile_levels]
        loss = DistributionLoss(distribution="Normal", level=levels)

        model_kwargs: dict = dict(
            input_size=self.input_size,
            h=self.horizon,
            hidden_size=self.hidden_size,
            n_head=self.n_head,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            max_steps=self.max_steps,
            loss=loss,
            scaler_type="robust",
            gradient_clip_val=self.gradient_clip_val,
            accelerator=ACCELERATOR,
            random_seed=self.seed,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        if self.futr_exog_list:
            model_kwargs["futr_exog_list"] = self.futr_exog_list
        if self.hist_exog_list:
            model_kwargs["hist_exog_list"] = self.hist_exog_list
        if self.early_stop_patience > 0:
            model_kwargs["early_stop_patience_steps"] = self.early_stop_patience
        if ACCELERATOR == "gpu":
            model_kwargs["precision"] = PRECISION

        model = TFT(**model_kwargs)
        self._nf = NeuralForecast(models=[model], freq="h")
        log.info(
            "Fitting TFT (steps=%d, hidden=%d, heads=%d, device=%s, precision=%s)…",
            self.max_steps, self.hidden_size, self.n_head, ACCELERATOR, PRECISION,
        )
        # val_size is required when early stopping is active
        val_size = self.horizon if self.early_stop_patience > 0 else 0
        self._nf.fit(df=train_pd, val_size=val_size)

    def predict(
        self,
        horizon: int,
        exog_future: pl.DataFrame | None = None,
    ) -> ForecastResult:
        if self._nf is None or self._last_ts is None:
            raise RuntimeError("Call fit() before predict().")
        if horizon != self.horizon:
            raise ValueError(
                f"TFTForecaster was built with horizon={self.horizon}; "
                f"cannot predict horizon={horizon}."
            )
        t0 = time.perf_counter()

        pred_kwargs: dict = {}
        if exog_future is not None and self.futr_exog_list:
            pred_kwargs["futr_df"] = to_nf_df(exog_future)

        preds = self._nf.predict(**pred_kwargs)
        forecast_cols = [c for c in preds.columns if c not in ("unique_id", "ds")]

        # Point forecast: median / mean column
        point_col = next(
            (c for c in forecast_cols if "-50" in c or "mean" in c.lower()),
            forecast_cols[0],
        )
        point = parse_nf_forecast(preds, point_col, self._last_ts, horizon)

        # Quantiles
        quantiles_df: pl.DataFrame | None = None
        if len(forecast_cols) > 1 and self.quantile_levels:
            q_map = {}
            for col in forecast_cols:
                for q in self.quantile_levels:
                    pct = int(q * 100)
                    if f"-{pct}" in col or f"lo-{pct}" in col or f"hi-{pct}" in col:
                        q_map[col] = q
            if q_map:
                quantiles_df = parse_nf_quantiles(preds, q_map, self._last_ts, horizon)

        return ForecastResult(
            point=point,
            quantiles=quantiles_df,
            model_name="TFT",
            elapsed_sec=time.perf_counter() - t0,
            metadata={"accelerator": ACCELERATOR, "hidden_size": self.hidden_size},
        )

    @property
    def supports_exogenous(self) -> bool:
        return True

    @property
    def supports_quantiles(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Optuna HPO
    # ------------------------------------------------------------------

    def tune(
        self,
        train: pl.DataFrame,
        n_trials: int = 10,
        timeout: int = 3600,
        horizon: int = 24,
        n_origins: int = 3,
    ) -> dict:
        """Run Optuna HPO minimising walk-forward MASE.

        Limited to 10 trials by default — TFT is expensive to train.
        """
        import optuna  # noqa: PLC0415

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from chronoforge.evaluation.splitter import walk_forward_mase  # noqa: PLC0415

        def objective(trial: "optuna.Trial") -> float:  # type: ignore[name-defined]
            params = {
                "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
                "n_head": trial.suggest_categorical("n_head", [4, 8]),
                "learning_rate": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
                "dropout": trial.suggest_float("dropout", 0.0, 0.3),
                "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            }
            # Ensure hidden_size is divisible by n_head
            if params["hidden_size"] % params["n_head"] != 0:
                return float("inf")
            candidate = TFTForecaster(
                input_size=self.input_size,
                horizon=horizon,
                max_steps=min(self.max_steps, 50),  # cheap trials
                **params,
            )
            return walk_forward_mase(candidate, train, n_origins=n_origins, horizon=horizon)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
        log.info("TFT Optuna best: %s  (MASE=%.4f)", study.best_params, study.best_value)
        return study.best_params
