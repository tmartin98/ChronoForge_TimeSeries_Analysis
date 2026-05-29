# ChronoForge — System Documentation (English)

## What is this application?

**ChronoForge** is an end-to-end time-series forecasting benchmark platform that compares **13 models** head-to-head: state-of-the-art AI foundation models (Chronos, TimesFM, Moirai, TimeGPT) against classical machine learning solutions (LightGBM, N-BEATS, TFT, AutoARIMA, etc.).

The primary domain is **European electricity day-ahead price forecasting** (ENTSO-E prices for HU/DE/AT markets), with NHL game statistics as a secondary use case.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Data Sources                          │
│   ENTSO-E API       Open-Meteo API       NHL API         │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│            Ingestion Layer  (Prefect)                    │
│  Hourly price & weather download,                        │
│  schema validation (Pydantic), fault-tolerant retry      │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│              Storage Layer  (DuckDB)                     │
│  prices · weather_hourly · nhl_games                     │
│  forecasts · model_metrics                               │
└──────────┬──────────────────────┬────────────────────────┘
           ▼                      ▼
┌──────────────────┐   ┌──────────────────────────────────┐
│  Feature Engine  │   │           Model Zoo              │
│  (Polars)        │   │  13 models behind a unified      │
│  Lags, rolling,  │   │  BaseForecaster interface        │
│  weather exog    │   └──────────────┬───────────────────┘
└──────────────────┘                  ▼
                       ┌──────────────────────────────────┐
                       │       Postprocessing             │
                       │  Conformal prediction (MAPIE)    │
                       │  Hierarchical reconciliation      │
                       │  (MinT – Nixtla)                 │
                       └──────────────┬───────────────────┘
                                      ▼
                       ┌──────────────────────────────────┐
                       │    MLflow Artifact Store         │
                       │  Metrics tracking, model registry│
                       └──────────────┬───────────────────┘
                                      ▼
                       ┌──────────────────────────────────┐
                       │       Flask Webapp               │
                       │  Dashboard · Forecast · Compare  │
                       │  Leaderboard · REST API          │
                       └──────────────────────────────────┘
```

---

## Components in detail

### 1. Data Sources

| Source | Content | API Key |
|--------|---------|---------|
| ENTSO-E Transparency Platform | Day-ahead electricity prices (€/MWh), hourly resolution, HU/DE/AT markets | Yes (free registration) |
| Open-Meteo | Hourly weather: temperature, wind speed, solar radiation, cloud cover — Budapest/Berlin/Vienna | No — completely free |
| NHL API | Team and player statistics, match results | No |

### 2. Ingestion Layer

The `src/chronoforge/ingestion/` directory contains the data download clients:
- `entsoe.py` — ENTSO-E REST API client built on `entsoe-py`, with exponential backoff retry
- `weather.py` — Open-Meteo archive and forecast API (async, using `httpx`)
- `nhl.py` — NHL statistics downloader

Orchestration is handled by **Prefect** (`pipelines/ingest_flow.py`): runs daily, refreshing all markets and locations.

### 3. Storage Layer (DuckDB)

All data is stored in a single **DuckDB** file (`data/curated/chronoforge.duckdb`). The schema consists of five tables:

| Table | Content |
|-------|---------|
| `prices` | Electricity day-ahead prices (timestamp, market, price_eur_mwh) |
| `weather_hourly` | Weather observations (timestamp, location, temperature_2m, wind_speed_10m, …) |
| `nhl_games` | NHL match results and statistics |
| `forecasts` | Model predictions (run_at, model_name, market, y_hat, lower_90, upper_90) |
| `model_metrics` | Evaluation metrics (MASE, sMAPE, 90% coverage, p95 latency) |

Upsert logic is idempotent: repeated runs do not create duplicates.

### 4. Feature Engine

`src/chronoforge/features/` implements a Polars-based feature transformation pipeline:
- **Lag features**: 1, 2, 24, 48, 168-hour lags
- **Rolling statistics**: moving average, standard deviation, min/max with configurable windows
- **Weather exogenous variables**: temperature + wind joined with the prices table
- **Calendar features**: hour of day, day of week, weekend flag, public holiday, month

### 5. Model Zoo

Unified `BaseForecaster` interface (`models/base.py`):

```python
class BaseForecaster:
    def fit(self, train: pl.DataFrame) -> None: ...
    def predict(self, horizon: int, exog_future=None) -> ForecastResult: ...
```

The `ForecastResult` dataclass contains the point forecast, quantile intervals, model name, and inference latency.

**13 implemented models:**

| Category | Models |
|----------|--------|
| Baseline | Naïve, Seasonal Naïve (24h) |
| Statistical | AutoARIMA, AutoETS |
| Machine Learning | LightGBM |
| Deep Learning | N-BEATS, N-HiTS, PatchTST, TFT |
| Foundation models | Chronos (Amazon), TimesFM (Google), Moirai (Salesforce), TimeGPT (Nixtla) |

The model registry uses lazy loading: heavy foundation models (GB-sized weights) are only loaded into memory on the first call, cached with `lru_cache`.

### 6. Postprocessing

- **Conformal Prediction (MAPIE)**: distribution-free, calibrated 90% prediction intervals — not heuristic ±2σ, but coverage-guaranteed.
- **Hierarchical Reconciliation (MinT)**: the MinT algorithm from Nixtla's `hierarchicalforecast` library produces coherent forecasts across the market hierarchy.

### 7. Evaluation Framework

- **Walk-forward cross-validation**: sktime `ExpandingWindowSplitter` — no data leakage
- **Diebold-Mariano test** (`evaluation/diebold_mariano.py`): statistically significant model difference testing
- **MCB (Multiple Comparison with the Best) plot**: Demšar-style rank diagram
- **Metrics**: MASE, sMAPE, 90% coverage, p95 inference latency

### 8. Flask Webapp

Four main pages, Blueprint-based structure:

| Page | URL | Function |
|------|-----|---------|
| Dashboard | `/` | Latest forecast chart + leaderboard table |
| Forecast | `/forecast` | Model and market selection, HTMX-powered live chart |
| Compare | `/compare` | Multiple model overlay on a single chart |
| Leaderboard | `/leaderboard` | MASE/sMAPE rankings, filterable by time window (7/14/30/90 days) |

REST API:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/healthz` | GET | Health check |
| `/api/forecast` | POST | Run a forecast for model + market + horizon |
| `/api/models` | GET | List available models |

---

## Technology Stack

### Backend
| Technology | Version | Role |
|------------|---------|------|
| Python | 3.11 | Primary language |
| Flask | 3.x | Web framework (app factory pattern) |
| DuckDB | 1.0+ | Embedded analytical database |
| Polars | ≥1.0 | Data manipulation (Pandas alternative, 5–10× faster) |
| MLflow | 2.x | Experiment tracking and model registry |
| Prefect | 2.x | Pipeline orchestration |
| Pydantic | v2 | Schema validation |
| MAPIE | ≥0.9 | Conformal prediction |

### Models
| Technology | Role |
|------------|------|
| chronos-forecasting | Amazon Chronos T5-based foundation model |
| uni2ts (Moirai) | Salesforce masked encoder foundation model |
| timesfm | Google decoder-only foundation model |
| neuralforecast | N-BEATS, N-HiTS, TFT, PatchTST |
| statsforecast | AutoARIMA, AutoETS |
| mlforecast + lightgbm | LightGBM wrapper with automatic lag features |

### Frontend
| Technology | Role |
|------------|------|
| Jinja2 | Server-side HTML templating |
| Tailwind CSS | Utility-first CSS framework (CDN) |
| HTMX | Dynamic UI updates without JavaScript |
| Plotly.js | Interactive time-series charts (zoom, hover) |

### Infrastructure
| Technology | Role |
|------------|------|
| uv | Python package manager |
| Docker + docker-compose | Containerisation |
| GitHub Actions | CI/CD |

---

## Data Flow — lifecycle of a forecast request

```
1. POST /api/forecast  {model: "lgbm", market: "HU", horizon: 24}
          │
          ▼
2. Validation (horizon: 1–168, lookback: 24–8760)
          │
          ▼
3. Load model from registry (lazy import + lru_cache)
          │
          ▼
4. DuckDB query: last N hours of prices (fetch_history)
          │
          ▼
5. model.fit(history) → model.predict(horizon)
          │
          ▼
6. ForecastResult → upsert_forecasts(con, df) → DuckDB
          │
          ▼
7. JSON response: {predictions, quantiles, elapsed_sec}
```

---

## Running locally

```powershell
# Start the webapp
F:\MLProjects\ChronoForge\.venv\Scripts\python.exe -m flask `
  --app "chronoforge.webapp.app:create_app()" run --debug --port 5001

# Weather data backfill (no API key required)
python -m chronoforge.pipelines.ingest_flow  # runs weather tasks

# Electricity price ingestion (ENTSO-E API key required)
$env:ENTSOE_API_KEY="<key>"
python -m chronoforge.pipelines.ingest_flow
```

---

## Running tests

```powershell
# Unit tests (73 sprint 1-7 + 50 sprint 8 = 123 tests total)
.venv\Scripts\python -m pytest tests/unit -v

# Webapp tests only
.venv\Scripts\python -m pytest tests/unit/test_webapp.py -v
```
