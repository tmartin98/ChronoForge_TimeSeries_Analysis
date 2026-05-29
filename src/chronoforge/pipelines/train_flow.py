"""Training pipeline: fit all baseline models, log to MLflow, print leaderboard.

CLI
---
    uv run python -m chronoforge.pipelines.train_flow \\
        --models naive,snaive_24,snaive_168,arima,ets,lgbm \\
        --dataset energy_hu --horizon 24 --n-origins 5

The script:
1. Loads feature parquet (or synthetic fallback).
2. Applies train/val/test split via ``SplitConfig``.
3. Fits each selected model on train.
4. Evaluates via walk-forward CV on val.
5. Logs params + metrics to MLflow.
6. Prints a ranked MASE leaderboard.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl

from chronoforge.evaluation.splitter import mase, rmse, smape, walk_forward_mase
from chronoforge.features.pipeline import DEFAULT_SPLIT, SplitConfig, apply_split
from chronoforge.models.base import BaseForecaster, ForecastResult
from chronoforge.models.naive import NaiveForecaster, SeasonalNaiveForecaster
from chronoforge.models.statsforecast_models import AutoARIMAForecaster, AutoETSForecaster
from chronoforge.models.lgbm import LightGBMForecaster
from chronoforge.models.nbeats_model import NBEATSForecaster, NHITSForecaster
from chronoforge.models.tft_model import TFTForecaster
from chronoforge.models.patchtst_model import PatchTSTForecaster
from chronoforge.models.chronos_adapter import ChronosForecaster
from chronoforge.models.timesfm_adapter import TimesFMForecaster
from chronoforge.models.moirai_adapter import MoiraiForecaster
from chronoforge.models.timegpt_adapter import TimeGPTForecaster

log = logging.getLogger(__name__)

MLFLOW_URI = "http://localhost:5000"
EXPERIMENT_NAME = "chronoforge_baselines"

FEATURE_PARQUET = Path("data/features/energy_features.parquet")


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def _build_models(model_keys: list[str], horizon: int = 24) -> dict[str, BaseForecaster]:
    registry: dict[str, BaseForecaster] = {
        "naive":        NaiveForecaster(),
        "snaive_24":    SeasonalNaiveForecaster(period=24),
        "snaive_168":   SeasonalNaiveForecaster(period=168),
        "arima":        AutoARIMAForecaster(season_length=24),
        "ets":          AutoETSForecaster(season_length=24),
        "lgbm":         LightGBMForecaster(),
        # --- Deep Learning ---
        "nbeats":       NBEATSForecaster(input_size=168, horizon=horizon),
        "nhits":        NHITSForecaster(input_size=168, horizon=horizon),
        "tft":          TFTForecaster(input_size=168, horizon=horizon),
        "patchtst":     PatchTSTForecaster(input_size=512, horizon=horizon),
        # --- Foundation models ---
        "chronos":      ChronosForecaster(),
        "chronos_tiny": ChronosForecaster(model_id="amazon/chronos-t5-tiny"),
        "timesfm":      TimesFMForecaster(),
        "moirai":       MoiraiForecaster(),
        "timegpt":      TimeGPTForecaster(),
    }
    unknown = set(model_keys) - set(registry)
    if unknown:
        raise ValueError(f"Unknown models: {unknown}. Choose from {list(registry)}")
    return {k: registry[k] for k in model_keys}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_data(dataset: str) -> pl.DataFrame:
    if FEATURE_PARQUET.exists():
        log.info("Loading features from %s", FEATURE_PARQUET)
        return pl.read_parquet(FEATURE_PARQUET)
    log.warning("Feature parquet not found — generating synthetic data for demonstration.")
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415
    rng = np.random.default_rng(42)
    n = 24 * 365 * 3  # 3 years hourly
    base = datetime(2022, 1, 1, tzinfo=timezone.utc)
    t = np.arange(n)
    price = (
        60
        + 20 * np.sin(2 * np.pi * t / 24)
        + 10 * np.sin(2 * np.pi * t / (24 * 365))
        + rng.normal(0, 8, n)
    )
    return pl.DataFrame({
        "timestamp": [base + timedelta(hours=i) for i in range(n)],
        "market": "HU",
        "y": price,
    })


# ---------------------------------------------------------------------------
# Run one model
# ---------------------------------------------------------------------------

def _run_model(
    name: str,
    model: BaseForecaster,
    train: pl.DataFrame,
    val: pl.DataFrame,
    horizon: int,
    n_origins: int,
    tune_lgbm: bool = False,
) -> dict[str, Any]:
    """Fit, evaluate, and return metrics dict."""
    target_col = "y" if "y" in train.columns else "price_eur_mwh"

    # Ensure column named 'y' for statsforecast / naive models
    if target_col != "y":
        train = train.rename({target_col: "y"})
        val = val.rename({target_col: "y"})

    # Optional Optuna HPO for LightGBM
    if tune_lgbm and isinstance(model, LightGBMForecaster):
        log.info("[%s] Running Optuna HPO…", name)
        best_params = model.tune(train, n_trials=50, timeout=3600, horizon=horizon, n_origins=n_origins)
        model = LightGBMForecaster(**best_params)

    # Walk-forward CV on val
    cv_mase = walk_forward_mase(model, val, n_origins=n_origins, horizon=horizon)

    # Refit on full train for final evaluation
    t_fit = time.perf_counter()
    try:
        model.fit(train)
    except Exception as exc:  # noqa: BLE001
        log.error("[%s] fit() failed: %s", name, exc)
        return {"model": name, "cv_mase": float("inf"), "error": str(exc)}
    elapsed_fit = time.perf_counter() - t_fit

    result: ForecastResult = model.predict(horizon)

    # Compute metrics on val head (first horizon rows)
    val_y = val["y"].head(horizon).to_numpy()
    pred_y = result.point["y_hat"].to_numpy()[: len(val_y)]
    train_y = train["y"].to_numpy()

    metrics = {
        "model": name,
        "cv_mase": cv_mase,
        "val_mase": mase(val_y, pred_y, train_y),
        "val_smape": smape(val_y, pred_y),
        "val_rmse": rmse(val_y, pred_y),
        "fit_sec": elapsed_fit,
        "predict_sec": result.elapsed_sec,
    }
    return metrics


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def _log_to_mlflow(name: str, metrics: dict[str, Any], params: dict[str, Any]) -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        for k, v in metrics.items():
            if isinstance(v, float) and np.isfinite(v):
                mlflow.log_metric(k, v)


# ---------------------------------------------------------------------------
# Leaderboard printer
# ---------------------------------------------------------------------------

def _print_leaderboard(results: list[dict[str, Any]]) -> None:
    ranked = sorted(results, key=lambda r: r.get("cv_mase", float("inf")))
    print("\n" + "=" * 60)
    print(f"{'MASE Leaderboard':^60}")
    print("=" * 60)
    print(f"{'Rank':<5} {'Model':<24} {'CV MASE':>8} {'Val MASE':>9} {'sMAPE':>7} {'RMSE':>8}")
    print("-" * 60)
    for i, r in enumerate(ranked, 1):
        cv = r.get("cv_mase", float("inf"))
        vm = r.get("val_mase", float("nan"))
        sm = r.get("val_smape", float("nan"))
        rm = r.get("val_rmse", float("nan"))
        print(f"{i:<5} {r['model']:<24} {cv:>8.4f} {vm:>9.4f} {sm:>7.2f} {rm:>8.2f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def run_training(
    model_keys: list[str],
    dataset: str = "energy_hu",
    horizon: int = 24,
    n_origins: int = 5,
    tune_lgbm: bool = False,
    mlflow_enabled: bool = True,
) -> list[dict[str, Any]]:
    df = _load_data(dataset)
    splits = apply_split(df)
    train = splits["train"]
    val   = splits["val"]

    models = _build_models(model_keys, horizon=horizon)
    results: list[dict[str, Any]] = []

    for name, model in models.items():
        log.info("Running model: %s", name)
        metrics = _run_model(name, model, train, val, horizon, n_origins, tune_lgbm)
        results.append(metrics)

        if mlflow_enabled:
            try:
                _log_to_mlflow(name, metrics, params={"horizon": horizon, "model": name})
            except Exception as exc:  # noqa: BLE001
                log.warning("MLflow logging failed for %s: %s", name, exc)

    _print_leaderboard(results)
    return results


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ChronoForge baseline training pipeline")
    p.add_argument("--models", default="naive,snaive_24,snaive_168,arima,ets,lgbm,nbeats,nhits,tft,patchtst,chronos_tiny,timesfm",
                   help="Comma-separated list of models to run")
    p.add_argument("--dataset", default="energy_hu")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--n-origins", type=int, default=5)
    p.add_argument("--tune-lgbm", action="store_true",
                   help="Run Optuna HPO on LightGBM (slow)")
    p.add_argument("--no-mlflow", action="store_true",
                   help="Disable MLflow logging (useful if server is not running)")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
    args = _parse_args()
    run_training(
        model_keys=args.models.split(","),
        dataset=args.dataset,
        horizon=args.horizon,
        n_origins=args.n_origins,
        tune_lgbm=args.tune_lgbm,
        mlflow_enabled=not args.no_mlflow,
    )
