# 07 — Sprint 3: Klasszikus baseline modellek

> **Status**: not-started
> **Becsült munkamennyiség**: ~15 óra
> **Előfeltétel**: [06_sprint2_features.md](06_sprint2_features.md)

---

## 🎯 Cél

`BaseForecaster` interfész + 5 baseline modell az egységes API mögött: Naive, SeasonalNaive, AutoARIMA, AutoETS, LightGBM (Optuna-tuned). MLflow tracking + walk-forward CV runner.

## 📋 Előfeltételek

- `data/features/energy_features.parquet` készen.
- MLflow container fut (Sprint 0 DoD).

---

## 🪜 Lépések

### 1. `BaseForecaster` abstract class
`src/chronoforge/models/base.py`:
```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
import polars as pl

@dataclass
class ForecastResult:
    point: pl.DataFrame              # cols: timestamp, y_hat
    quantiles: pl.DataFrame | None   # cols: timestamp, q_0.05, q_0.5, q_0.95
    model_name: str
    elapsed_sec: float
    metadata: dict

class BaseForecaster(ABC):
    @abstractmethod
    def fit(self, train: pl.DataFrame, **kwargs) -> None: ...
    @abstractmethod
    def predict(self, horizon: int, exog_future: pl.DataFrame | None = None) -> ForecastResult: ...
    @property
    @abstractmethod
    def supports_exogenous(self) -> bool: ...
    @property
    @abstractmethod
    def supports_quantiles(self) -> bool: ...
```

### 2. Naive baseline-ok
- `NaiveForecaster`: `y_hat[t+h] = y[t]`.
- `SeasonalNaiveForecaster(period=24)`: `y_hat[t+h] = y[t + h - 24]`.
- `SeasonalNaiveForecaster(period=168)` heti.

⚠️ **Sose hagyd ki ezeket!** A MASE értelmezhetetlen nélkülük; sokszor megalázzák a komplex modelleket.

### 3. AutoARIMA (statsforecast)
```python
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
sf = StatsForecast(models=[AutoARIMA(season_length=24)], freq="h", n_jobs=-1)
sf.fit(df=train_pd)  # cols: unique_id, ds, y, (X exog)
forecast = sf.predict(h=24, X_df=exog_future)
```

### 4. AutoETS
- statsforecast `AutoETS(season_length=24)`.
- Tipp: log-transform negatív értékek miatt nem mehet — `IdentityTransform`.

### 5. LightGBM (mlforecast wrapper)
```python
from mlforecast import MLForecast
import lightgbm as lgb
fcst = MLForecast(
    models={"lgbm_q05": lgb.LGBMRegressor(objective="quantile", alpha=0.05),
            "lgbm_q50": lgb.LGBMRegressor(objective="quantile", alpha=0.50),
            "lgbm_q95": lgb.LGBMRegressor(objective="quantile", alpha=0.95)},
    freq="h",
    lags=[1, 24, 168],
    lag_transforms={1: [lambda x: x.rolling(24).mean()]},
    date_features=["hour", "dayofweek", "month"],
)
fcst.fit(train_pd)
preds = fcst.predict(h=24, X_df=exog_future)
```

### 6. Optuna HPO LightGBM-re
```python
import optuna
def objective(trial):
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 16, 256),
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child", 5, 100),
        "feature_fraction": trial.suggest_float("feat_frac", 0.5, 1.0),
    }
    # walk-forward CV
    return walk_forward_mase(LightGBMForecaster(**params), df)
study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50)
```

### 7. Walk-forward CV runner
`src/chronoforge/evaluation/splitter.py`:
```python
def walk_forward_splits(df: pl.DataFrame, n_origins: int, horizon: int, step: int):
    end = df["timestamp"].max()
    for i in range(n_origins):
        origin = end - timedelta(hours=step*i + horizon)
        yield df.filter(pl.col("timestamp") <= origin), \
              df.filter((pl.col("timestamp") > origin) &
                         (pl.col("timestamp") <= origin + timedelta(hours=horizon)))
```

### 8. MLflow logging
```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("chronoforge_baselines")
with mlflow.start_run(run_name="lgbm_tuned"):
    mlflow.log_params(params)
    mlflow.log_metric("mase", mase_value)
    mlflow.log_metric("smape", smape_value)
    mlflow.log_artifact("predictions.parquet")
```

### 9. Pipeline runner
`src/chronoforge/pipelines/train_flow.py`:
```bash
uv run python -m chronoforge.pipelines.train_flow \
    --models naive,snaive_24,snaive_168,arima,ets,lgbm \
    --dataset energy_hu --horizon 24
```

---

## ✅ Definition of Done

- [ ] Mind az 5 baseline implementálva, `BaseForecaster` interfész alatt.
- [ ] MLflow UI-ban legalább 5 run látható az `chronoforge_baselines` experimentben.
- [ ] LightGBM Optuna study befejezve, best params logolva.
- [ ] Leaderboard print: MASE rangsor.
- [ ] Unit teszt: minden modell `fit + predict` smoke test szintetikus adaton.

---

## ✨ Előnyök

- **Egységes interfész** → később trivial új modell hozzáadása.
- **Statsforecast** brutálisan gyors (Numba-JIT) — még AutoARIMA is OK 1000 series-re.
- **mlforecast LightGBM** wrapper feature engineering-et is intézi.
- **Quantile LightGBM** = natív prediction interval (50% + 90%).

## ⚠️ Hátrányok

- **AutoARIMA seasonal_length=168** órás adaton **lassú** lehet — vagy daily aggregálni vagy `seasonal=False`.
- **mlforecast pandas-only** — `to_pandas()` overhead.
- **Optuna 50 trial** időigényes — ha kell, csökkentsd 20-ra.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| AutoARIMA hibázik degenerate seriesre | `try/except`, fallback `Naive` |
| LightGBM quantile crossing (q05 > q50) | Post-process: `np.sort(quantiles)` |
| MLflow logging túl sok artifactot | Csak final eval — ne minden CV fold |
| Optuna trial timeout | `timeout=3600` per study |
| Walk-forward overlap incorrect | Unit teszt: train_end < test_start mindig |

---

## 🎯 Várható eredmény (sanity check)

| Modell | MASE (HU 24h forecast) | Megjegyzés |
|--------|------------------------|------------|
| Naive | ~1.2–1.5 | Túl rossz |
| SeasonalNaive_24 | ~0.7–0.9 | Erős baseline |
| AutoARIMA | ~0.6–0.8 | OK |
| AutoETS | ~0.65–0.85 | Hasonló |
| LightGBM tuned | **~0.40–0.55** | Várt nyertes klasszikus oldalon |

Ha drasztikusan más → bug van valahol (target leakage / split overlap).

---

## 🔗 Következő lépés

→ [08_sprint4_deep_learning.md](08_sprint4_deep_learning.md)
