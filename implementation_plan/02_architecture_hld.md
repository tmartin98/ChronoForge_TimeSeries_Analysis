# 02 — Architektúra (HLD), mappastruktúra, adatmodell

> **Status**: not-started
> **Olvasási idő**: ~20 perc
> **Előfeltétel**: [01_use_case_and_data.md](01_use_case_and_data.md)

---

## 🎯 Cél

Rögzítsük a magas szintű architektúrát, komponens-felelősségeket, mappastruktúrát és adatsémákat, hogy a fejlesztés alatt mindenki (és te is, 3 hét múlva) ugyanazt értse a rendszer alatt.

---

## 🏛️ HLD diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                          ChronoForge Platform                         │
└──────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  │  ENTSO-E API │   │  NHL API     │   │  Open-Meteo  │
  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘
         │                  │                  │
         └──────────────────┼──────────────────┘
                            ▼
              ┌─────────────────────────────┐
              │   INGESTION LAYER           │
              │   (Prefect flows + Pydantic)│
              └─────────────┬───────────────┘
                            ▼
              ┌─────────────────────────────┐
              │   STORAGE LAYER             │
              │   - Raw:   Parquet (DVC)    │
              │   - Curated: DuckDB         │
              │   - Features: Parquet       │
              └─────────────┬───────────────┘
                            ▼
        ┌───────────────────┼───────────────────────┐
        ▼                   ▼                       ▼
  ┌──────────┐      ┌───────────────┐      ┌──────────────┐
  │ FEATURE  │      │   TRAINING     │      │  EVALUATION  │
  │ ENGINE   │◄─────┤   ORCHESTRATOR │─────►│  FRAMEWORK   │
  │ (Polars) │      │   (unified API)│      │ (CV, DM test)│
  └──────────┘      └───────┬────────┘      └──────┬───────┘
                            ▼                      │
                  ┌─────────────────────┐          │
                  │   MODEL ZOO         │          │
                  │ ┌─────────────────┐ │          │
                  │ │ Foundation:     │ │          │
                  │ │  Chronos        │ │          │
                  │ │  TimesFM        │ │          │
                  │ │  Moirai         │ │          │
                  │ │  TimeGPT (API)  │ │          │
                  │ ├─────────────────┤ │          │
                  │ │ Classical:      │ │          │
                  │ │  ARIMA, ETS     │ │          │
                  │ │  Theta          │ │          │
                  │ ├─────────────────┤ │          │
                  │ │ ML/DL:          │ │          │
                  │ │  LightGBM       │ │          │
                  │ │  N-BEATS, NHITS │ │          │
                  │ │  TFT, PatchTST  │ │          │
                  │ └─────────────────┘ │          │
                  └──────────┬──────────┘          │
                             ▼                     ▼
                  ┌─────────────────────────────────────┐
                  │  POSTPROCESSING                     │
                  │  - Conformal Prediction (MAPIE)     │
                  │  - Hierarchical Reconciliation (MinT)│
                  └────────────────┬────────────────────┘
                                   ▼
                  ┌─────────────────────────────────────┐
                  │  ARTIFACT STORE                     │
                  │  MLflow Tracking (metrics + models) │
                  └────────────────┬────────────────────┘
                                   ▼
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
  ┌─────────────┐         ┌──────────────────┐       ┌────────────────┐
  │ FLASK API   │         │  JINJA2 WEB UI   │       │  CI/CD         │
  │ /forecast   │         │  Dashboard       │       │  GitHub Actions│
  │ /compare    │         │  Plotly charts   │       │  Eval gates    │
  │ /eval       │         │  Live demo       │       │                │
  └─────────────┘         └──────────────────┘       └────────────────┘
```

## 🧩 Komponens-felelősségek

| Komponens | Felelősség | Tech |
|-----------|-----------|------|
| **Ingestion** | API hívások, retry, schema validáció, raw parquet írás | Prefect, httpx, Pydantic v2 |
| **Storage** | Raw / curated / feature layers szétválasztása | DVC, DuckDB, Parquet |
| **Feature Engine** | Lag, rolling, calendar, holiday, weather join | Polars, holidays |
| **Model Zoo** | Egységes `BaseForecaster` interfész minden modellnek | Saját abstraction + adapter pattern |
| **Training Orchestrator** | CV split, hyperparam config, model.fit | Hydra, Optuna |
| **Evaluation** | Walk-forward CV, metrikák, statisztikai tesztek | sktime, statsforecast metrics |
| **Postprocessing** | Conformal intervals, hierarchical reconciliation | MAPIE, hierarchicalforecast |
| **Artifact Store** | Experiment tracking | MLflow |
| **API + UI** | REST endpoints + dashboard | Flask, Jinja2, Plotly |

## 🔄 Adatfolyam (sequence)

```
1. Cron/Prefect timer trigger (napi 06:00 UTC)
2. Ingestion flow → új óra/nap adat → raw/ parquet
3. Validation → Pydantic schema + Great Expectations
4. Feature build → curated DuckDB tábla update
5. Training trigger (heti / on-demand):
   a. Load curated data
   b. Walk-forward split (expanding window)
   c. For each model in zoo: fit → predict → log to MLflow
6. Eval framework: aggregate metrics, run DM test, generate report
7. Best model promoted to "production" tag in MLflow Registry
8. API serves the production model
9. UI dashboard reads MLflow + DuckDB → visualize
```

---

## 📁 Mappastruktúra

```
ChronoForge/
├── README.md
├── IMPLEMENTATION_PLAN.md
├── implementation_plan/          ← ez a mappa
├── pyproject.toml                ← uv / poetry
├── Makefile
├── docker-compose.yml
├── Dockerfile
├── .github/
│   └── workflows/
│       ├── ci.yml                ← tests, lint, type-check
│       └── eval.yml              ← weekly eval re-run
├── config/
│   ├── data/        {energy,nhl}.yaml
│   ├── model/       {chronos,timesfm,lightgbm,...}.yaml
│   └── experiment/  full_benchmark.yaml
├── src/chronoforge/
│   ├── ingestion/   {entsoe,nhl,weather}.py
│   ├── storage/     {duckdb_io,parquet_io}.py
│   ├── features/    {calendar,lag,weather_join}.py
│   ├── models/      base.py + {chronos,timesfm,moirai,timegpt,
│   │                lightgbm,nbeats,tft,arima,ensemble}_adapter.py
│   ├── evaluation/  {splitter,metrics,diebold_mariano,reporter}.py
│   ├── postprocess/ {conformal,reconciliation}.py
│   ├── pipelines/   {ingest_flow,train_flow}.py
│   └── webapp/      app.py + routes/ + templates/ + static/
├── notebooks/       01_eda → 04_results
├── tests/           unit/ + integration/ + synthetic.py
├── data/            raw/ + curated/ + features/   (DVC tracked)
└── mlruns/          MLflow tracking
```

---

## 🗄️ Adatmodell — DuckDB sémák

### `prices` (curated, hourly)

```sql
CREATE TABLE prices (
    timestamp     TIMESTAMP NOT NULL,    -- UTC, hourly
    market        VARCHAR NOT NULL,      -- 'HU', 'DE', 'AT'
    price_eur_mwh DOUBLE NOT NULL,
    source        VARCHAR NOT NULL,      -- 'ENTSOE'
    ingested_at   TIMESTAMP NOT NULL,
    PRIMARY KEY (timestamp, market)
);
CREATE INDEX idx_prices_market_ts ON prices(market, timestamp);
```

### `weather`

```sql
CREATE TABLE weather (
    timestamp        TIMESTAMP NOT NULL,
    location         VARCHAR NOT NULL,   -- 'budapest', 'berlin'
    temp_c           DOUBLE,
    wind_speed_ms    DOUBLE,
    solar_radiation  DOUBLE,
    cloud_cover_pct  DOUBLE,
    PRIMARY KEY (timestamp, location)
);
```

### `features_energy` (training-ready, materialized view)

```sql
CREATE TABLE features_energy AS
SELECT
    p.timestamp,
    p.market,
    p.price_eur_mwh AS y,
    EXTRACT(hour FROM p.timestamp)  AS hour,
    EXTRACT(dow  FROM p.timestamp)  AS dow,
    EXTRACT(month FROM p.timestamp) AS month,
    CASE WHEN EXTRACT(dow FROM p.timestamp) IN (0,6) THEN 1 ELSE 0 END AS is_weekend,
    LAG(p.price_eur_mwh, 24)  OVER w AS lag_24h,
    LAG(p.price_eur_mwh, 168) OVER w AS lag_1w,
    AVG(p.price_eur_mwh) OVER (PARTITION BY p.market ORDER BY p.timestamp
        ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING) AS roll_mean_1w,
    w.temp_c, w.wind_speed_ms, w.solar_radiation
FROM prices p
LEFT JOIN weather w
    ON p.timestamp = w.timestamp
   AND w.location  = CASE p.market WHEN 'HU' THEN 'budapest' ELSE 'berlin' END
WINDOW w AS (PARTITION BY p.market ORDER BY p.timestamp);
```

### `forecasts` (prediction store)

```sql
CREATE TABLE forecasts (
    run_id          UUID NOT NULL,
    model_name      VARCHAR NOT NULL,
    target_ts       TIMESTAMP NOT NULL,
    forecast_origin TIMESTAMP NOT NULL,
    horizon_hours   INTEGER NOT NULL,
    market          VARCHAR NOT NULL,
    y_hat           DOUBLE NOT NULL,
    y_lower_90      DOUBLE,
    y_upper_90      DOUBLE,
    y_lower_50      DOUBLE,
    y_upper_50      DOUBLE,
    PRIMARY KEY (run_id, model_name, target_ts, market)
);
```

---

## 🤔 Architektúra-szintű előnyök

- **Layered separation**: raw → curated → feature → forecast → eval — minden réteg külön testelhető, debug-olható.
- **Adapter pattern a model zoo-ra**: új modell hozzáadása = új fájl, nem rendszer-szintű refaktor.
- **Storage = DuckDB**: zéró infra-overhead (in-process), de SQL-szintű analitika.
- **MLflow registry**: automatizált staging/prod promotion.

## ⚠️ Architektúra-szintű hátrányok / kompromisszumok

- **Single-node** rendszer (nincs Spark/Dask) → 10M+ sornál szét fog esni. Tudatos választás portfolio-scope miatt.
- **DuckDB nem multi-writer** → ha párhuzamos ingest flow írna, lock kell.
- **MLflow self-host** → ha sok artifactot logolsz, gyorsan nőhet a tracking dir.

## ⚠️ Architektúra-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| **DuckDB concurrent write** crash | Single-writer Prefect orchestration; ne két flow írjon egyszerre |
| **Polars vs. library elvárások** (mlforecast, neuralforecast pandas-t vár) | Adapter határon konvertálj: `.to_pandas()` |
| **MLflow tracking dir szétnőtt** | Cleanup script + `gitignore mlruns/` |
| **Storage tier inconsistency** (raw és curated szétcsúszik) | DVC pin + Great Expectations check ingestion után |

---

## ✅ Definition of Done

- [ ] Mappastruktúra létrehozva (üres `__init__.py`-ekkel).
- [ ] HLD diagram exportálva PNG-be (mermaid vagy excalidraw).
- [ ] DuckDB sémák DDL fájlban (`migrations/001_init.sql`).
- [ ] README-be belinkelve az architektúra ábra.

---

## 🔗 Következő lépés

→ [03_tech_stack.md](03_tech_stack.md) a konkrét library választásokhoz.
