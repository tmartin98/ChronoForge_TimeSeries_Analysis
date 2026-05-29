# ChronoForge — Idősoros Előrejelzés Foundation Modellekkel

> **Projekt kódnév**: ChronoForge
> **Tagline**: *"Forge production-grade forecasts from foundation models to gradient boosting."*
> **Verzió**: 1.0 (Implementation Plan)
> **Dátum**: 2026
> **Szerző**: Data Science Portfolio Project

---

## 📑 Tartalomjegyzék

1. [Executive Summary](#1-executive-summary)
2. [Projekt célok és sikerkritériumok](#2-projekt-célok-és-sikerkritériumok)
3. [Use Case választás és indoklás](#3-use-case-választás-és-indoklás)
4. [Adatforrások javaslata](#4-adatforrások-javaslata)
5. [Architektúra terv (HLD)](#5-architektúra-terv-hld)
6. [Tech stack részletes indoklással](#6-tech-stack-részletes-indoklással)
7. [Adatmodell és sémák](#7-adatmodell-és-sémák)
8. [Modellezési stratégia](#8-modellezési-stratégia)
9. [Step-by-step megvalósítási útmutató](#9-step-by-step-megvalósítási-útmutató)
10. [Webapp (Flask + Jinja2) terv](#10-webapp-flask--jinja2-terv)
11. [MLOps és deployment](#11-mlops-és-deployment)
12. [Evaluation framework](#12-evaluation-framework)
13. [Rizikók részletes elemzése](#13-rizikók-részletes-elemzése)
14. [Előnyök és hátrányok modellenként](#14-előnyök-és-hátrányok-modellenként)
15. [Mérföldkövek és időbeosztás](#15-mérföldkövek-és-időbeosztás)
16. [Portfolio prezentációs stratégia](#16-portfolio-prezentációs-stratégia)
17. [Költségbecslés](#17-költségbecslés)
18. [Továbbfejlesztési lehetőségek](#18-továbbfejlesztési-lehetőségek)

---

## 1. Executive Summary

### Mit építünk?
**ChronoForge** egy end-to-end idősoros előrejelzési platform, amely **head-to-head** összehasonlítja a 2024–2026 közötti foundation modelleket (Chronos, TimeGPT, Moirai, TimesFM) a klasszikus state-of-the-art megoldásokkal (LightGBM, N-BEATS, Temporal Fusion Transformer) **több domain**-en keresztül.

### Mit demonstrálunk vele?
1. **Modern technikai mélység**: foundation model paradigm értése (zero-shot, few-shot, fine-tuning).
2. **Klasszikus DS skill**: feature engineering, gradient boosting, idősor-statisztika.
3. **Rigorózus evaluation**: nem hype, hanem számokkal alátámasztott modellválasztás.
4. **Production-ready gondolkodás**: MLOps pipeline, monitoring, conformal intervals, hierarchikus reconciliation.
5. **Üzleti értelmezhetőség**: nem csak MAPE számok, hanem költség-impact és bizonytalanság-kezelés.

### Miért most?
- **2024–2025** robbant a TS foundation model szcéna: Chronos (Amazon, 2024), TimesFM (Google, 2024), Moirai (Salesforce, 2024), TimeGPT (Nixtla, 2023). **2026-ra production-ready** szintre érkeztek, de **kevés** mérnök ért hozzájuk *valódi* benchmark szinten.
- A HR/recruiter szempontból ez **„forefront of the field"** projekt — különösen MSc-szinten erős szignál.

### Differenciátor a többi „forecasting projekt"-től
A legtöbb Kaggle/portfolio projekt: *„fittelek egy Prophet-et és kész"*. A **ChronoForge** ezzel szemben:
- **3 paradigm × 4+ modell × 2 domain × statisztikailag validált összehasonlítás**.
- **Conformal prediction**-nel kalibrált bizonytalansági intervallumok (nem fake confidence).
- **Hierarchikus reconciliation** (pl. tartomány → részleg → SKU szintű egységes előrejelzés).
- **Interaktív webapp**, ahol a recruiter live tudja kipróbálni.

---

## 2. Projekt célok és sikerkritériumok

### Üzleti célok
| # | Cél | Mérhető kimenet |
|---|-----|-----------------|
| B1 | Foundation modellek **valós teljesítményének** mérése zero-shot setupban | Min. 3 foundation model benchmarkolva 2 dataseten |
| B2 | Klasszikus baseline-ok kompetitív erejének demonstrálása | LightGBM modell <10%-on belül a legjobb foundation modelhez vagy verve azt |
| B3 | Kalibrált bizonytalansági intervallumok | Empirical coverage 90% ± 2% a target 90%-os intervallumra |
| B4 | Reprodukálható, production-ready pipeline | One-command deploy (Docker), CI/CD futtatható eval |

### Technikai célok
| # | Cél | Mérhető kimenet |
|---|-----|-----------------|
| T1 | Multi-model orchestration framework | `forecast(model_name, series, horizon) → ForecastResult` egységes API |
| T2 | Statisztikailag szignifikáns összehasonlítás | Diebold-Mariano teszt, MCB plot (Multiple Comparisons with the Best) |
| T3 | Hierarchikus reconciliation | MinT (Minimum Trace) optimal reconciliation implementálva |
| T4 | Latency benchmark | p50/p95/p99 inference latency per modell |

### Sikerkritériumok (Definition of Done)
- ✅ Min. 2 domain teljes pipeline-nal lefedve (pl. energia + NHL).
- ✅ Min. 6 modell head-to-head: 3 foundation + 1 classical statistical (ARIMA/ETS) + 2 ML (LightGBM, N-BEATS/TFT).
- ✅ Eval report (markdown + plot-ok) generálva.
- ✅ Webapp deploy-olva (legalább lokál Docker + Render/Railway/Fly.io).
- ✅ README + architektúra-diagram + 5–10 perces demo videó.
- ✅ Reprodukálhatóság: `make install && make eval` futtat mindent.

---

## 3. Use Case választás és indoklás

### Javasolt elsődleges use case: **Magyar villamosenergia-piaci ár-előrejelzés (HUPX day-ahead)**

#### Miért ez?
| Szempont | Indoklás |
|----------|----------|
| **Adat-elérhetőség** | HUPX, ENTSO-E Transparency Platform — ingyenes, API-n elérhető, óránkénti felbontás |
| **Üzleti relevancia** | Energetikai cégek, traderek, ipari fogyasztók valós problémája |
| **Technikai gazdagság** | Erős szezonalitás (napi/heti/éves), exogén változók (időjárás, gáz ár), regime shiftek (2022 energiakrízis) |
| **Magyar kontextus** | Helyi munkaerőpiacon kiemelkedő (MVM, MOL, E.ON, MAVIR) |
| **Hosszú historikus adat** | 2010-től elérhető, ez >130k óra |
| **Predict difficulty** | Reálisan nehéz → demonstrálja, hogy nem trivial benchmark dataseten csalsz |

#### Másodlagos use case: **NHL meccs-statisztikák idősoros komponensei** (kapcsolódik a hockey projektedhez!)
- **Téma**: csapat teljesítmény-metrikák (xG/meccs, Corsi%, PDO) idősorként → következő 5 meccs előrejelzése.
- **Adat**: `nhl-api-py`, `hockey-reference.com` scrape, MoneyPuck.com.
- **Hierarchikus aspektus**: liga → division → team → player szintű forecast reconciliation.
- **Bónusz**: integrálható a meglévő hockey platformoddal — **portfólió narratíva!**

#### Harmadlagos use case (opcionális): **Kripto idősor (BTC/ETH órás OHLCV)**
- **Pro**: könnyen elérhető (Binance/CCXT), modern.
- **Kontra**: financial time series → notoriously hard, könnyen overfit, hype-themed. **Csak akkor**, ha a portfolio crypto-affin álláshelyre megy.

### Végső javaslat
**Energiapiac (elsődleges) + NHL (másodlagos)** kombináció. Indokok:
1. Két **eltérő karakterű** dataset → bemutatja, hogy a modellválasztás **domain-függő** (kulcs senior insight).
2. NHL integráció **storyline-t ad** a meglévő portfólióval.
3. Energia = „komoly üzleti use case", NHL = „kreatív cross-project synergy".

---

## 4. Adatforrások javaslata

### 4.1 Elsődleges: Energia
| Forrás | URL / API | Tartalom | Licensz |
|--------|-----------|----------|---------|
| **ENTSO-E Transparency** | `transparency.entsoe.eu` REST API (`entsoe-py` lib) | EU-szintű day-ahead árak, terhelés, generáció | Ingyenes, regisztráció kell |
| **HUPX** | `hupx.hu` napi CSV-k | Magyar day-ahead spot | Ingyenes letöltés |
| **MAVIR** | `mavir.hu` | Rendszerterhelés, generáció Magyarországon | Ingyenes |
| **Open-Meteo** | `open-meteo.com` ingyenes API | Időjárás (hőmérséklet, szél, napsugárzás) — exogén változó | Ingyenes, no API key |
| **EIA (US backup)** | `eia.gov/opendata` | Ha EU adat nehézkes | Ingyenes, API key |

**Ajánlott setup**: 2018-01-01 → 2025-12-31 órás HU/DE/AT day-ahead árak + Open-Meteo időjárás Budapestre. Ez ~70k sor, manageable.

### 4.2 Másodlagos: NHL
| Forrás | URL | Tartalom |
|--------|-----|----------|
| **NHL Stats API** | `api-web.nhle.com` (`nhl-api-py` Python wrapper) | Meccsek, lőtt gólok, statok |
| **MoneyPuck** | `moneypuck.com/data.htm` | xG, advanced stats CSV-k |
| **Hockey-Reference** | scrape | History 1917-től |
| **Natural Stat Trick** | NST scrape | Per-game team metrics |

**Ajánlott setup**: 2010–2025 közötti regular season meccsek, 32 csapat, ~30 meccs/csapat/szezon = ~150k team-game observation.

### 4.3 Benchmark / Sanity-check adatok
Foundation modellek **pretraining adatában** szerepelhetnek public benchmarkok → **leakage**! Tehát kerüld a tisztán M4/M5/ETT/Weather benchmarkon való éles összehasonlítást. Használj **friss** adatot (post-2024) az igazi zero-shot validáláshoz.

### 4.4 Szintetikus adat-generátor (development hez)
Gyors fejlesztéshez generálj szintetikus AR(p) + szezonális + zaj idősort:
```python
# tests/synthetic.py — gyors iterációhoz, nem éles eval-hez
```

---

## 5. Architektúra terv (HLD)

### 5.1 Magas szintű architektúra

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
  │ (tsfresh,│      │   (unified API)│      │ (CV, DM test)│
  │ Polars)  │      └───────┬────────┘      └──────┬───────┘
  └──────────┘              │                      │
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
                  │ │  N-BEATS        │ │          │
                  │ │  TFT            │ │          │
                  │ │  PatchTST       │ │          │
                  │ └─────────────────┘ │          │
                  └──────────┬──────────┘          │
                             │                     │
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

### 5.2 Komponens-felelősségek

| Komponens | Felelősség | Tech |
|-----------|-----------|------|
| **Ingestion** | API hívások, retry, schema validáció, raw parquet írás | Prefect, httpx, Pydantic v2 |
| **Storage** | Raw / curated / feature layers szétválasztása | DVC, DuckDB, Parquet |
| **Feature Engine** | Lag, rolling, calendar, holiday, weather join | Polars, holidays, tsfresh |
| **Model Zoo** | Egységes `BaseForecaster` interfész minden modellnek | Saját abstraction + adapter pattern |
| **Training Orchestrator** | CV split, hyperparam config, model.fit | Hydra, Optuna |
| **Evaluation** | Walk-forward CV, metrikák, statisztikai tesztek | sktime, statsforecast metrics |
| **Postprocessing** | Conformal intervals, hierarchical reconciliation | MAPIE, hierarchicalforecast |
| **Artifact Store** | Experiment tracking | MLflow |
| **API + UI** | REST endpoints + dashboard | Flask, Jinja2, Plotly |

### 5.3 Adatfolyam (Sequence)

```
1. Cron/Prefect timer trigger (napi 06:00 UTC)
2. Ingestion flow → új óra/nap adat letöltése → raw/ parquet
3. Validation → Pydantic schema + Great Expectations checks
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

### 5.4 Mappastruktúra

```
ChronoForge/
├── README.md
├── IMPLEMENTATION_PLAN.md      ← ez a fájl
├── pyproject.toml              ← uv / poetry
├── Makefile
├── docker-compose.yml
├── Dockerfile
├── .github/
│   └── workflows/
│       ├── ci.yml              ← tests, lint, type-check
│       └── eval.yml            ← weekly eval re-run
├── config/
│   ├── data/
│   │   ├── energy.yaml
│   │   └── nhl.yaml
│   ├── model/
│   │   ├── chronos.yaml
│   │   ├── timesfm.yaml
│   │   ├── lightgbm.yaml
│   │   └── ...
│   └── experiment/
│       └── full_benchmark.yaml
├── src/chronoforge/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── entsoe.py
│   │   ├── nhl.py
│   │   └── weather.py
│   ├── storage/
│   │   ├── duckdb_io.py
│   │   └── parquet_io.py
│   ├── features/
│   │   ├── calendar.py
│   │   ├── lag.py
│   │   └── weather_join.py
│   ├── models/
│   │   ├── base.py             ← BaseForecaster ABC
│   │   ├── chronos_adapter.py
│   │   ├── timesfm_adapter.py
│   │   ├── moirai_adapter.py
│   │   ├── timegpt_adapter.py
│   │   ├── lightgbm_model.py
│   │   ├── nbeats_model.py
│   │   ├── tft_model.py
│   │   ├── arima_model.py
│   │   └── ensemble.py
│   ├── evaluation/
│   │   ├── splitter.py         ← walk-forward CV
│   │   ├── metrics.py          ← MASE, sMAPE, CRPS, WIS, pinball
│   │   ├── diebold_mariano.py
│   │   └── reporter.py
│   ├── postprocess/
│   │   ├── conformal.py        ← MAPIE wrapper
│   │   └── reconciliation.py   ← MinT
│   ├── pipelines/
│   │   ├── ingest_flow.py      ← Prefect flow
│   │   └── train_flow.py
│   └── webapp/
│       ├── app.py              ← Flask
│       ├── routes/
│       │   ├── api.py
│       │   └── views.py
│       ├── templates/
│       │   ├── base.html
│       │   ├── dashboard.html
│       │   ├── compare.html
│       │   └── forecast.html
│       └── static/
│           ├── css/
│           └── js/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_experiments.ipynb
│   ├── 03_foundation_models.ipynb
│   └── 04_results_analysis.ipynb
├── tests/
│   ├── unit/
│   ├── integration/
│   └── synthetic.py
├── data/                       ← DVC tracked
│   ├── raw/
│   ├── curated/
│   └── features/
└── mlruns/                     ← MLflow tracking
```

---

## 6. Tech stack részletes indoklással

### 6.1 Core ML libraries

| Library | Verzió (2026 stable) | Miért |
|---------|---------------------|-------|
| **chronos-forecasting** | `>=1.5` | Amazon Chronos T5-alapú, jó zero-shot baseline |
| **timesfm** | `>=2.0` | Google decoder-only TS LLM, erős multivariate setupban |
| **uni2ts** (Moirai) | `>=1.2` | Salesforce, masked encoder, jó multi-frequency-re |
| **nixtla** | `>=0.6` | TimeGPT API client |
| **neuralforecast** | `>=1.7` | N-BEATS, NHITS, TFT, PatchTST egységes API |
| **statsforecast** | `>=1.7` | AutoARIMA, ETS, Theta — gyorsabb mint statsmodels |
| **mlforecast** | `>=0.13` | Nixtla LightGBM wrapper TS-re (lag features automatikus) |
| **lightgbm** | `>=4.3` | Klasszikus baseline |
| **sktime** | `>=0.30` | Splitter és metrikák egységes interface |
| **MAPIE** | `>=0.9` | Conformal prediction (split conformal, CV+, EnbPI for TS) |
| **hierarchicalforecast** | `>=0.4` | Nixtla MinT/OLS/WLS reconciliation |

### 6.2 Adat + infrastruktúra

| Library | Miért |
|---------|-------|
| **Polars** | 5–10× gyorsabb Pandas-nál nagy TS-en, lazy eval |
| **DuckDB** | In-process analytical DB, parquet-natív |
| **DVC** | Adat-verziókövetés, reprodukálhatóság |
| **MLflow** | Experiment tracking + model registry, ingyenes self-host |
| **Hydra** | Konfig management — több modell × több dataset combinatorikára kötelező |
| **Optuna** | HPO LightGBM/N-BEATS-hez (foundation modellt nem tuningoljuk!) |
| **Prefect 2.x** | Orchestration, ingestion flow-k |
| **Pydantic v2** | Schema validation ingest layeren |
| **Great Expectations** | Data quality gates |

### 6.3 Webapp + deployment

| Library | Miért |
|---------|-------|
| **Flask** | Kérted; egyszerű, jól ismert |
| **Jinja2** | Flask natív templating |
| **Plotly.js** | Interaktív TS chart-ok, hover, zoom |
| **HTMX** | Modern, JS-free interaktivitás (ne legyen React overkill) |
| **Tailwind CSS** | Gyors, modern UI |
| **Gunicorn + nginx** | Production serving |
| **Docker + docker-compose** | Container deploy |
| **GitHub Actions** | CI/CD |

### 6.4 Stack-választási döntések (ADR-szerű)

**ADR-001: Polars > Pandas**
- *Kontextus*: 70k+ óra adat, sok feature transformation.
- *Döntés*: Polars elsődleges. Pandas csak ott, ahol library kényszerít.
- *Trade-off*: Steeper learning curve, kisebb ökoszisztéma.

**ADR-002: Foundation modell — local-first**
- *Döntés*: Chronos, TimesFM, Moirai **lokálisan** futnak (HuggingFace). TimeGPT csak **opcionális** (API, fizetős credit limit után).
- *Indok*: Reprodukálhatóság, költségmentesség, nincs internet-függőség.

**ADR-003: Flask > FastAPI**
- *Indok*: User kérte. Egyébként FastAPI lenne preferált async + automatic OpenAPI miatt.
- *Mitigáció*: Flask 3.0 + Pydantic-szerű marshalling (`flask-pydantic`).

**ADR-004: No Kubernetes**
- *Indok*: Portfolio projekt → overkill. Docker Compose + Render/Fly.io elég.

---

## 7. Adatmodell és sémák

### 7.1 Curated `prices` tábla (DuckDB)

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

### 7.2 `weather` tábla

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

### 7.3 `features` tábla (training-ready)

```sql
CREATE TABLE features_energy AS
SELECT
    p.timestamp,
    p.market,
    p.price_eur_mwh AS y,
    -- calendar
    EXTRACT(hour FROM p.timestamp) AS hour,
    EXTRACT(dow  FROM p.timestamp) AS dow,
    EXTRACT(month FROM p.timestamp) AS month,
    CASE WHEN EXTRACT(dow FROM p.timestamp) IN (0,6) THEN 1 ELSE 0 END AS is_weekend,
    -- lags
    LAG(p.price_eur_mwh, 24)  OVER w AS lag_24h,
    LAG(p.price_eur_mwh, 168) OVER w AS lag_1w,
    -- rolling
    AVG(p.price_eur_mwh) OVER (PARTITION BY p.market ORDER BY p.timestamp
        ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING) AS roll_mean_1w,
    -- exogenous
    w.temp_c, w.wind_speed_ms, w.solar_radiation
FROM prices p
LEFT JOIN weather w
    ON p.timestamp = w.timestamp
   AND w.location  = CASE p.market WHEN 'HU' THEN 'budapest' ... END
WINDOW w AS (PARTITION BY p.market ORDER BY p.timestamp);
```

### 7.4 `forecasts` tábla (predictions store)

```sql
CREATE TABLE forecasts (
    run_id          UUID NOT NULL,
    model_name      VARCHAR NOT NULL,
    target_ts       TIMESTAMP NOT NULL,
    forecast_origin TIMESTAMP NOT NULL,  -- mikor készült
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

## 8. Modellezési stratégia

### 8.1 Egységes `BaseForecaster` interfész

```python
# src/chronoforge/models/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
import polars as pl

@dataclass
class ForecastResult:
    point: pl.DataFrame          # cols: timestamp, y_hat
    quantiles: pl.DataFrame | None  # cols: timestamp, q_0.05, q_0.5, q_0.95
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

Minden modell ezt implementálja → **adapter pattern**.

### 8.2 Modell-mátrix

| Modell | Típus | Exog | Quantile native | Zero-shot | Tuning szükséges |
|--------|-------|------|----------------|-----------|------------------|
| Naive / SeasonalNaive | Baseline | ❌ | ❌ | ✅ | ❌ |
| AutoARIMA | Statistical | ✅ | ❌ (bootstrap) | ❌ (per-series fit) | ❌ |
| AutoETS | Statistical | ❌ | ✅ | ❌ | ❌ |
| LightGBM (mlforecast) | ML | ✅ | ✅ (quantile loss) | ❌ | ✅ (Optuna) |
| N-BEATS | DL | ❌ | ❌ | ❌ | ✅ |
| NHITS | DL | ✅ | ✅ | ❌ | ✅ |
| TFT | DL | ✅ | ✅ | ❌ | ✅ (drága) |
| PatchTST | DL | ✅ | ❌ | ❌ | ✅ |
| **Chronos-T5-Large** | Foundation | ❌ | ✅ (sample-based) | ✅ | opcionális fine-tune |
| **TimesFM-2.0** | Foundation | korlátozott | ✅ | ✅ | opcionális |
| **Moirai-Large** | Foundation | ✅ | ✅ | ✅ | opcionális |
| **TimeGPT** | Foundation (API) | ✅ | ✅ | ✅ | API fine-tune |

### 8.3 Cross-validation stratégia

**Walk-forward expanding window** (NEM random shuffle!).

```
|----train----|val|         h=24
|------train------|val|     h=24
|--------train--------|val| h=24
```

- **Test set**: utolsó 90 nap, **érintetlen** a foundation modellek pretrain-jétől (post-2024 adat).
- **Validation**: 30 nap rolling, 7 fold.
- **Horizon**: 24h (day-ahead), 168h (heti) — két benchmark.

### 8.4 Evaluation metrikák

| Metrika | Mit mér | Mikor használjuk |
|---------|---------|-----------------|
| **MASE** | Scaled MAE seasonal naive-hez | Fő pont-előrejelzési metrika (skála-független) |
| **sMAPE** | Symmetric percent error | Másodlagos, könnyen értelmezhető |
| **RMSE** | Squared error | Ha nagy hibák extra büntetése fontos |
| **CRPS** | Continuous Ranked Probability Score | Probabilisztikus minőség |
| **WIS** | Weighted Interval Score | Quantile-alapú probabilisztikus eval |
| **Pinball loss @ q** | Quantile-specifikus | Tail risk értékelés |
| **Coverage @ 90%** | Empirikus lefedettség | Konformális kalibráció |
| **Latency p50/p95** | Inference idő | Production szempont |

### 8.5 Statisztikai szignifikancia

- **Diebold-Mariano teszt** páronkénti modell-összehasonlításhoz.
- **Multiple Comparisons with the Best (MCB) plot** több modellre Nemenyi-teszttel.
- **Bootstrap confidence interval** a metrikákra (1000 resample).

### 8.6 Conformal Prediction

Két megközelítés:
1. **Split Conformal** (egyszerűbb): kalibrációs setre számolunk residual quantile-okat.
2. **EnbPI** (Ensemble Batch Prediction Intervals — Xu & Xie 2021): TS-specifikus, jól működik nem-exchangeable adatra.

**Library**: MAPIE `MapieTimeSeriesRegressor` az EnbPI-hez.

```python
from mapie.regression import MapieTimeSeriesRegressor
mapie = MapieTimeSeriesRegressor(estimator=base_model, method="enbpi", agg_function="mean")
mapie.fit(X_train, y_train)
y_pred, y_pis = mapie.predict(X_test, alpha=0.1)  # 90% interval
```

### 8.7 Hierarchikus reconciliation

Példa NHL hierarchia:
```
                    NHL_TOTAL
                  /          \
              EAST             WEST
            /     \          /      \
        ATL_DIV  MET_DIV  CEN_DIV  PAC_DIV
          /  \                       /  \
       team1 team2 ...           team15 team16
```

**Probléma**: ha függetlenül forecast-olunk minden szinten, az aggregátum nem konzisztens.

**Megoldás**: **MinT (Minimum Trace) reconciliation** — kovariancia-becslés alapú optimal projection.

```python
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace

hrec = HierarchicalReconciliation(reconcilers=[MinTrace(method='ols'),
                                                MinTrace(method='mint_shrink')])
reconciled = hrec.reconcile(Y_hat_df, S=summing_matrix, tags=tags)
```

---

## 9. Step-by-step megvalósítási útmutató

### Fázis 0: Setup (Sprint 0)

**Cél**: működő dev env, repo, CI.

```powershell
# 1. Repo init
cd f:\MLProjects\ChronoForge
git init
uv init --package chronoforge
uv add polars duckdb mlflow hydra-core prefect pydantic
uv add --dev pytest ruff mypy pre-commit

# 2. Pre-commit
pre-commit install

# 3. CI skeleton
mkdir -p .github/workflows
# ci.yml: lint + type-check + unit tests

# 4. DVC
uv add dvc
dvc init
dvc remote add -d storage gdrive://...   # vagy local

# 5. Docker skeleton
# Dockerfile + docker-compose.yml
```

**Definition of Done**: `make lint test` zöld, CI fut PR-en.

---

### Fázis 1: Data ingestion (Sprint 1)

**Cél**: ENTSO-E + Open-Meteo + NHL adat raw parquetbe.

**Lépések**:
1. `src/chronoforge/ingestion/entsoe.py` — `fetch_day_ahead(market, start, end) -> pl.DataFrame`.
2. Schema validáció Pydantic-kal.
3. Idempotens upsert DuckDB-be (`MERGE INTO`).
4. Prefect flow: `daily_ingest_flow`.
5. Backfill script: 2018–2025 historikus letöltés.
6. Open-Meteo időjárás join.
7. NHL API client + raw parquet.
8. DVC track: `dvc add data/raw/`.
9. Unit tesztek mock API response-okkal.

**Definition of Done**:
- `python -m chronoforge.pipelines.ingest_flow` lefut hibátlanul.
- DuckDB-ben `SELECT COUNT(*) FROM prices` > 60000.
- Great Expectations check pass.

---

### Fázis 2: Feature engineering (Sprint 2)

**Cél**: training-ready feature táblák.

**Lépések**:
1. `features/calendar.py` — hour, dow, month, holiday flag (`holidays.Hungary()`).
2. `features/lag.py` — lag 1, 24, 168; rolling mean/std 24h, 168h.
3. `features/weather_join.py` — temporal join + interpoláció.
4. Stationarity check (ADF teszt) jegyzőkönyv `notebooks/01_data_exploration.ipynb`-ben.
5. Outlier detection (IQR + visual inspection).
6. EDA report: szezonalitás dekompozíció (STL), autokorreláció (ACF/PACF), wavelet spektrum.

**Definition of Done**: feature parquet exportálva, EDA notebook renderelve `notebooks/01_*.html`-ként.

---

### Fázis 3: Baseline modellek (Sprint 3)

**Cél**: klasszikus baseline-ok futnak az egységes interface mögött.

**Lépések**:
1. `BaseForecaster` ABC implementálása.
2. `NaiveForecaster`, `SeasonalNaiveForecaster` (24h, 168h szezonalitás).
3. `AutoARIMAForecaster` (statsforecast wrapper).
4. `AutoETSForecaster`.
5. `LightGBMForecaster` (mlforecast alapú, quantile regression 0.05, 0.5, 0.95).
6. Optuna HPO LightGBM-re (50 trial).
7. Walk-forward CV runner.
8. MLflow logging integrálva.

**Definition of Done**: `python -m chronoforge.pipelines.train_flow --models naive,snaive,arima,ets,lgbm` lefut, MLflow UI-ban látszanak a runok.

---

### Fázis 4: Deep learning modellek (Sprint 4)

**Cél**: N-BEATS, NHITS, TFT, PatchTST a zooban.

**Lépések**:
1. `neuralforecast` library integráció.
2. Adapter osztályok minden modellhez.
3. GPU detect + fallback CPU-ra.
4. Mixed precision training (TFT-hez kritikus).
5. Early stopping + checkpoint.
6. Hyperparam config Hydra YAML-ekben.
7. Optuna HPO (limitált budget, pl. 20 trial / modell).

**Definition of Done**: minden DL modell lefut, training loss konvergál, predict shape helyes.

**Risk note**: GPU nélkül TFT órákig futhat. Ha nincs CUDA, használj **Colab Pro** vagy **vast.ai** kis instance-t a training-re, mentsd MLflow Registry-be a model artifactot.

---

### Fázis 5: Foundation modellek (Sprint 5)

**Cél**: Chronos, TimesFM, Moirai zero-shot inference.

**Lépések**:

#### 5.1 Chronos
```python
from chronos import ChronosPipeline
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-large",
    device_map="cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.bfloat16,
)
forecast = pipeline.predict(
    context=torch.tensor(history_values),
    prediction_length=24,
    num_samples=100,  # for quantile estimation
)
quantiles = np.quantile(forecast.numpy(), [0.05, 0.5, 0.95], axis=1)
```

#### 5.2 TimesFM
```python
import timesfm
model = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(
        backend="gpu",
        per_core_batch_size=32,
        horizon_len=24,
        context_len=512,
    ),
    checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-2.0-500m-pytorch"),
)
forecast, quantiles = model.forecast(inputs=[history_array], freq=[0])  # 0=hourly
```

#### 5.3 Moirai
```python
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
module = MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-large")
model = MoiraiForecast(module=module, prediction_length=24, context_length=512,
                       patch_size="auto", num_samples=100,
                       target_dim=1, feat_dynamic_real_dim=3, past_feat_dynamic_real_dim=0)
forecasts = list(model.create_predictor(batch_size=32).predict(test_data.input))
```

#### 5.4 TimeGPT (opcionális)
```python
from nixtla import NixtlaClient
nixtla = NixtlaClient(api_key=os.getenv("NIXTLA_API_KEY"))
fcst = nixtla.forecast(df=df, h=24, level=[80, 90], freq='H')
```

5.5. **Batch inference optimalizálás** (Chronos T5-Large 700M param, lassú lehet) — batch_size = 64, bfloat16.

5.6. **Latency benchmark script** — p50/p95/p99 mérés 1000 inference call-on.

**Definition of Done**: minden foundation modell zero-shot futtatva, MLflow run logokkal.

---

### Fázis 6: Conformal prediction + Reconciliation (Sprint 6)

**Cél**: kalibrált intervallumok + hierarchikus konzisztencia.

**Lépések**:
1. MAPIE `EnbPI` wrap minden point forecaster fölé.
2. Coverage diagnostics: rolling coverage plot.
3. Hierarchikus aggregáció definíciója (NHL: liga→div→csapat).
4. `hierarchicalforecast` MinT integráció.
5. Reconciled vs. base forecast összehasonlítás.

**Definition of Done**: coverage 90%-os intervallumra empirikusan 88–92% között, MinT csökkenti az aggregált MASE-t a base-hez képest.

---

### Fázis 7: Evaluation framework + Report (Sprint 7)

**Cél**: gépiesen reprodukálható összehasonlító riport.

**Lépések**:
1. `evaluation/reporter.py` — összegyűjti az összes MLflow runt, leaderboard táblát generál.
2. Diebold-Mariano páronkénti összehasonlítás.
3. MCB diagram (matplotlib).
4. Per-horizon error plot (1h, 6h, 24h, 168h).
5. Per-regime breakdown (peak hours vs. off-peak; téli vs. nyári).
6. Markdown report autogenerálás Jinja2 templatebe.
7. PDF export (WeasyPrint).

**Definition of Done**: `make report` → `reports/benchmark_YYYY-MM-DD.md` + PDF.

---

### Fázis 8: Flask webapp (Sprint 8)

Lásd [10. szakasz](#10-webapp-flask--jinja2-terv).

---

### Fázis 9: Deployment + Demo (Sprint 9)

**Lépések**:
1. Dockerize: multi-stage build, slim base image.
2. `docker-compose.yml`: flask + mlflow + duckdb volume.
3. Deploy: **Fly.io** vagy **Render.com** (ingyenes tier).
4. Demo videó (Loom/OBS), 5–8 perc.
5. README polírozás: GIF preview, badges, architecture diagram (excalidraw/mermaid).
6. Blog post (Medium/dev.to) — extra portfolio boost.

---

## 10. Webapp (Flask + Jinja2) terv

### 10.1 Funkciók

| Route | View | Funkció |
|-------|------|---------|
| `GET /` | `dashboard.html` | Friss forecast a top modelltől, leaderboard preview |
| `GET /forecast` | `forecast.html` | User választ datasetet, modellt, horizont — interaktív Plotly chart |
| `GET /compare` | `compare.html` | Több modell egymás mellett ugyanazon series-re |
| `GET /leaderboard` | `leaderboard.html` | Benchmark táblázat sortable HTMX-szel |
| `GET /experiment/<id>` | `experiment.html` | MLflow run részletei |
| `POST /api/forecast` | JSON | Programatikus forecast endpoint |
| `GET /healthz` | JSON | Health check |

### 10.2 UI wireframe (dashboard)

```
┌────────────────────────────────────────────────────────────┐
│  ⚒  ChronoForge        [Dashboard][Compare][Leaderboard]   │
├────────────────────────────────────────────────────────────┤
│  Latest forecast: HU Day-Ahead Price            [Refresh]  │
│  Best model: Chronos-T5-Large    MASE: 0.42    🟢          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │                                                       │ │
│  │   [Plotly time-series chart, actual vs forecast,     ]│ │
│  │   [with 50% and 90% conformal intervals shaded       ]│ │
│  │                                                       │ │
│  └──────────────────────────────────────────────────────┘  │
│                                                            │
│  Top 5 models (last 7 days)                                │
│  ┌─────────────────┬───────┬────────┬─────────┐            │
│  │ Model           │ MASE  │ Cov 90%│ p95 lat │            │
│  ├─────────────────┼───────┼────────┼─────────┤            │
│  │ Chronos-T5-Lg   │ 0.42  │ 91.3%  │ 1200ms  │            │
│  │ LightGBM tuned  │ 0.45  │ 89.8%  │ 12ms    │  ⚡        │
│  │ TimesFM-2.0     │ 0.48  │ 88.1%  │ 850ms   │            │
│  │ TFT             │ 0.51  │ 92.0%  │ 320ms   │            │
│  │ AutoARIMA       │ 0.63  │ 87.5%  │ 80ms    │            │
│  └─────────────────┴───────┴────────┴─────────┘            │
└────────────────────────────────────────────────────────────┘
```

### 10.3 Flask app skeleton

```python
# src/chronoforge/webapp/app.py
from flask import Flask, render_template, request, jsonify
from chronoforge.models import get_forecaster
from chronoforge.storage import duckdb_io
import plotly.graph_objects as go
import plotly.io as pio

def create_app():
    app = Flask(__name__)

    @app.route("/")
    def dashboard():
        latest = duckdb_io.latest_forecast(market="HU")
        leaderboard = duckdb_io.leaderboard(window_days=7)
        chart_json = build_forecast_chart(latest)
        return render_template("dashboard.html",
                               leaderboard=leaderboard,
                               chart_json=chart_json)

    @app.route("/api/forecast", methods=["POST"])
    def api_forecast():
        body = request.get_json()
        model = get_forecaster(body["model"])
        history = duckdb_io.fetch_history(body["market"], body["lookback_hours"])
        result = model.predict(horizon=body["horizon"])
        return jsonify({
            "model": body["model"],
            "predictions": result.point.to_dicts(),
            "quantiles": result.quantiles.to_dicts() if result.quantiles is not None else None,
        })

    return app

def build_forecast_chart(forecast_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df["ts"], y=forecast_df["actual"], name="Actual"))
    fig.add_trace(go.Scatter(x=forecast_df["ts"], y=forecast_df["y_hat"], name="Forecast"))
    fig.add_trace(go.Scatter(
        x=list(forecast_df["ts"]) + list(forecast_df["ts"])[::-1],
        y=list(forecast_df["upper_90"]) + list(forecast_df["lower_90"])[::-1],
        fill='toself', fillcolor='rgba(0,100,200,0.15)', line=dict(width=0),
        name='90% CI'
    ))
    return pio.to_json(fig)
```

### 10.4 Jinja2 base template

```html
<!-- templates/base.html -->
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{% block title %}ChronoForge{% endblock %}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
  <script src="https://unpkg.com/htmx.org@1.9.12"></script>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-900">
  <nav class="bg-slate-900 text-white px-6 py-3 flex gap-6">
    <a href="/" class="font-bold">⚒ ChronoForge</a>
    <a href="/forecast">Forecast</a>
    <a href="/compare">Compare</a>
    <a href="/leaderboard">Leaderboard</a>
  </nav>
  <main class="max-w-6xl mx-auto p-6">
    {% block content %}{% endblock %}
  </main>
</body>
</html>
```

### 10.5 HTMX példa — model váltás reload nélkül

```html
<select name="model"
        hx-get="/forecast/chart"
        hx-target="#chart-container"
        hx-trigger="change">
  {% for m in models %}<option value="{{m}}">{{m}}</option>{% endfor %}
</select>
<div id="chart-container">{% include "_chart.html" %}</div>
```

---

## 11. MLOps és deployment

### 11.1 CI/CD pipeline

**`.github/workflows/ci.yml`**:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync
      - run: uv run ruff check .
      - run: uv run mypy src/
      - run: uv run pytest -v --cov=chronoforge
```

**`.github/workflows/eval.yml`** (heti benchmark re-run):
```yaml
name: Weekly Benchmark
on:
  schedule: [{cron: '0 6 * * MON'}]
  workflow_dispatch:
jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker compose up -d mlflow
      - run: uv run python -m chronoforge.pipelines.train_flow --config experiment/full_benchmark
      - run: uv run python -m chronoforge.evaluation.reporter
      - uses: peter-evans/create-pull-request@v6
        with: {title: "Weekly benchmark report", branch: auto/benchmark-${{github.run_number}}}
```

### 11.2 Monitoring

| Metrika | Eszköz |
|---------|--------|
| Data drift (PSI, KS test) | Evidently AI (heti report) |
| Model performance drift | MLflow + custom dashboard |
| Inference latency | Prometheus + Grafana (opcionális) |
| Coverage drift | Custom Plotly chart a webappban |

### 11.3 Model Registry workflow

```
Run experiment → MLflow log → if eval better → register as new version
                                            → tag "Staging" → manual review
                                            → tag "Production"
API only loads "Production" tagged model.
```

---

## 12. Evaluation framework

### 12.1 Benchmark riport struktúra (autogenerált)

```markdown
# ChronoForge Benchmark Report — 2026-MM-DD

## Dataset: HU Day-Ahead Energy Prices
- Period: 2025-10-01 → 2025-12-31 (test holdout)
- Horizon: 24 hours, walk-forward 90 origins

## Leaderboard (sorted by MASE)
| Rank | Model | MASE | sMAPE | RMSE | CRPS | Cov90 | p95 lat |
|------|-------|------|-------|------|------|-------|---------|
| 1 | Chronos-T5-Lg | 0.42 | 8.1% | 12.3 | 5.8 | 91.3% | 1200ms |
| 2 | LightGBM | 0.45 | 8.7% | 13.1 | 6.2 | 89.8% | 12ms |
| ...

## Diebold-Mariano significance matrix
[heatmap]

## Per-regime breakdown
- Peak hours (18–22): LightGBM wins
- Off-peak (02–05): Chronos wins
- Winter:  ...
- Summer:  ...

## Recommendation
> For HU day-ahead 24h forecasting, **LightGBM tuned** is the best
> price/performance trade-off (100× faster than Chronos with <7% MASE penalty).
> Use Chronos for hard regime-shift periods if latency budget allows.
```

### 12.2 Reprodukálhatóság

- `mlflow.set_experiment("chronoforge_v1")`
- Minden run loggol: git SHA, config hash, dataset hash (DVC), random seed.
- `make reproduce RUN_ID=abc123` → újra futtatja ugyanazt.

---

## 13. Rizikók részletes elemzése

| # | Rizikó | Valószínűség | Hatás | Mitigáció |
|---|--------|:----:|:----:|-----------|
| **R1** | **Foundation modell adat-leakage** — Chronos/TimesFM pretraining adatában szerepelhetnek public benchmarkok (M4, ETT, electricity hourly), így a zero-shot eredmény optimistikus | **Magas** | Magas | (a) Használj **post-2024 adatot**, ami biztosan nem volt pretrain corpusban. (b) Dokumentáld a leakage-kockázatot. (c) Privát/scraped dataset preferált. |
| R2 | **GPU hiánya** lassítja a fejlesztést (Chronos-Large ~700M param, TFT training) | Magas | Közepes | (a) CPU inference Chronos-**Small** (46M) változatra is. (b) Colab Pro / vast.ai bérelt GPU eval-okhoz. (c) ONNX export inference gyorsításra. |
| R3 | **TimeGPT API költség** kontrollálatlan | Közepes | Közepes | (a) Hard cap a request count-ra. (b) Cache forecastokat. (c) Tegye opcionálissá az egész TimeGPT integrációt (`if NIXTLA_API_KEY:`). |
| R4 | **ENTSO-E API rate limit / outage** | Közepes | Közepes | (a) Exponenciális backoff. (b) Local cache. (c) Backup forrás: EIA US dataset, vagy Kaggle Spanish electricity dataset. |
| R5 | **Modell-mátrix komplexitás** túlnő (12+ modell × 2 dataset × HPO) — soha nem készül el | **Magas** | Magas | (a) MVP: 4 modell × 1 dataset. (b) Incremental release. (c) Foundation modelleket zero-shot only (ne fine-tune-old MVP-ben). |
| R6 | **Reprodukálhatóság törik** — library API breaking changes (foundation modellek gyors evolúció) | Magas | Közepes | (a) Pin verziók (`uv.lock`). (b) Docker image hash-eli. (c) `tests/test_smoke.py` minden modellre. |
| R7 | **Statisztikai szignifikancia hiánya** — kevés test fold → DM teszt nem szignifikáns → bizonytalan conclusion | Közepes | Közepes | (a) Min. 90 walk-forward origins. (b) Block bootstrap CI. (c) Több dataseten replikálni. |
| R8 | **Conformal prediction nem-stationer adaton mis-calibrated** lehet | Közepes | Közepes | (a) EnbPI módszer (TS-aware). (b) Rolling coverage monitoring. (c) Adaptive Conformal Inference (Gibbs & Candès 2021) fallback. |
| R9 | **Hierarchikus reconciliation overhead** — kovariancia-mátrix nem invertálható | Közepes | Alacsony | (a) Shrinkage covariance estimator (`mint_shrink`). (b) Diagonal fallback. |
| R10 | **Webapp deploy** ingyenes tieren időszakos cold start, lassú a foundation model load | Magas | Alacsony | (a) Model preload background workerben. (b) Eager warmup at startup. (c) Limit web UI-t kis modellekre, nagyobb modellek csak batch-en. |
| R11 | **Library kompatibilitás konfliktus** (`neuralforecast` vs. `chronos` vs. `transformers` verziók) | Közepes | Magas | (a) Külön conda/uv environment-ek per modell, modular runner. (b) Docker per-model image (extreme case). |
| R12 | **Scope creep** — „még ezt is hozzáteszem" → soha nem deploy | **Nagyon magas** | Magas | (a) MVP definíció szigorú betartása. (b) Hét végén release-elj „good enough" verziót. (c) Backlog file. |
| R13 | **Időjárás-forecast** mint exogén változó **future leakage** — production-ben nem ismerjük az aktuális temp-t a forecast horizonra | Közepes | Magas | (a) Csak weather **forecast** (Open-Meteo forecast API), NEM observed. (b) Vagy lag-elt időjárás (24h előtt ismert). |
| R14 | **MLflow self-host** mérete elszáll (sok artifact) | Alacsony | Alacsony | (a) Csak final model artifact, ne intermediate. (b) Cleanup script. |
| R15 | **Etikai/legal**: kripto forecast deploy → user pénzügyi döntést hoz | Közepes (csak crypto esetén) | Magas | (a) Disclaimer minden oldalon. (b) „Not financial advice". (c) Inkább energiapiac-ot featureld. |

---

## 14. Előnyök és hátrányok modellenként

### 14.1 Chronos (Amazon, T5-based)
| Pro | Kontra |
|-----|--------|
| ✅ Jó zero-shot teljesítmény széles domain-en | ❌ Univariate only (exog változókhoz külön trükk kell) |
| ✅ Sample-based quantile → természetes uncertainty | ❌ Nagy (T5-Large 700M) → lassú CPU-n |
| ✅ HuggingFace ökoszisztéma, könnyű load | ❌ Long context truncation (512 token) — heti adatra rövid |
| ✅ Aktívan karbantartott (AWS) | ❌ Pretraining corpus átfedhet benchmark adatokkal |

### 14.2 TimesFM (Google, decoder-only)
| Pro | Kontra |
|-----|--------|
| ✅ Hosszabb context (2048) | ❌ Korlátozott exog support |
| ✅ Jól skálázódó multivariate setupra (2.0) | ❌ Új library, kevesebb community |
| ✅ Multi-horizon natívan | ❌ JAX/PyTorch verziók közti zavar |

### 14.3 Moirai (Salesforce, masked encoder)
| Pro | Kontra |
|-----|--------|
| ✅ Multivariate + exogenous natívan támogatva | ❌ GluonTS-szerű API → meredekebb learning curve |
| ✅ Multi-frequency (hourly, daily, monthly egyetlen modellben) | ❌ Inference batch tuning trükkös |
| ✅ Patch-based, jó hosszú szekvenciákra | |

### 14.4 TimeGPT (Nixtla, API)
| Pro | Kontra |
|-----|--------|
| ✅ Plug-and-play, nincs infra | ❌ Fizetős credit, vendor lock-in |
| ✅ Anomaly detection bonus feature | ❌ Closed source, nem reprodukálható |
| ✅ Exog változó támogatás | ❌ Adat kimegy 3rd party-hoz (compliance!) |

### 14.5 LightGBM (mlforecast)
| Pro | Kontra |
|-----|--------|
| ✅ **Brutálisan gyors** training + inference | ❌ Kézi feature engineering kell |
| ✅ Exog változók könnyű | ❌ Long-horizon multi-step recursive prediction error accumul. |
| ✅ Quantile loss → natív intervals | ❌ Nem captures complex nonlinear temporal dynamics |
| ✅ Reprodukálható, kicsi modell | |

### 14.6 N-BEATS / NHITS
| Pro | Kontra |
|-----|--------|
| ✅ Pure neural, no feature engineering | ❌ N-BEATS univariate, no exog |
| ✅ Interpretable basis decomposition | ❌ Training time, GPU preferred |
| ✅ NHITS: hierarchikus interpoláció — long horizon erős | |

### 14.7 TFT (Temporal Fusion Transformer)
| Pro | Kontra |
|-----|--------|
| ✅ Best-in-class **interpretability** (attention weights) | ❌ **Lassú training**, GPU heavy |
| ✅ Static + known future + observed past covariates külön kezelése | ❌ HPO kritikus, érzékeny |
| ✅ Native quantile output | ❌ Production deploy bonyolult |

### 14.8 ARIMA / ETS (klasszikus statisztikai)
| Pro | Kontra |
|-----|--------|
| ✅ Statisztikai elmélet → magyarázható | ❌ Per-series fit → sok seriesre lassú |
| ✅ Kis adatigény | ❌ Nemlineáris pattern-eket nem fog meg |
| ✅ Konfidencia-intervallum natív | ❌ Hosszú horizon-on degradál |

### 14.9 Foundation vs. Classical — Összesített nézet

| Szempont | Foundation modellek nyernek | Klasszikus/ML nyer |
|----------|----------------------------|-------------------|
| **Cold start** (kevés history) | ✅ Zero-shot | ❌ Insufficient data |
| **Hot regime** (sok history, stabil) | ❌ | ✅ Specialized fits better |
| **Exogenous változók** | Korlátozott (kivéve Moirai) | ✅ |
| **Latency** | ❌ 500–2000ms | ✅ 5–50ms |
| **Memória** | ❌ GB-os | ✅ MB-os |
| **Hosszú horizon** | Vegyes | Vegyes |
| **Probabilisztikus kimenet** | ✅ Native sampling | Quantile loss/conformal |
| **Tuning effort** | ✅ None (zero-shot) | ❌ HPO szükséges |

**Konklúzió (várható projektkimenet)**: A foundation modellek nyerni fognak **cold-start** és **regime-shift** szegmenseken; a klasszikus ML nyer **stable, exog-rich** környezetben. **Ensemble** valószínűleg felülmúlja mindkettőt.

---

## 15. Mérföldkövek és időbeosztás

> Heti ~10 munkaóra részidős fejlesztést feltételezve. Méretezd a kapacitásodhoz.

| Sprint | Fókusz | DoD |
|:------:|--------|-----|
| 0 | Repo, CI, Docker skeleton | `make lint test` zöld |
| 1 | Ingestion (ENTSO-E + weather + NHL) | 60k+ sor DuckDB-ben |
| 2 | Feature engineering + EDA | EDA notebook render |
| 3 | Baseline modellek (Naive, ARIMA, ETS, LightGBM) | MLflow runs láthatóak |
| 4 | DL modellek (N-BEATS, NHITS, TFT, PatchTST) | Training konvergál |
| 5 | Foundation modellek (Chronos, TimesFM, Moirai) | Zero-shot inference runs |
| 6 | Conformal + Reconciliation | Coverage 88–92% |
| 7 | Evaluation framework + report | `make report` működik |
| 8 | Flask webapp + Jinja2 UI | Dashboard live |
| 9 | Deploy + demo videó + README polírozás | Public URL + 5 perc demo |

**Buffer**: +1 sprint scope creep / refactor / blog post.

---

## 16. Portfolio prezentációs stratégia

### 16.1 README struktúra
1. **Hero**: animated GIF a dashboard-ról.
2. **TL;DR**: 3 mondat + headline metric ("Beat AutoARIMA by 33% MASE with Chronos zero-shot on HU energy prices").
3. **Architecture**: mermaid diagram.
4. **Results**: leaderboard táblázat + 1 plot.
5. **Tech stack badges**.
6. **Quickstart**: `docker compose up`.
7. **Deep dive links**: külön docs/ markdown-okra.

### 16.2 CV bullet point javaslatok
- *"Built ChronoForge: an end-to-end forecasting benchmark platform comparing 4 foundation models (Chronos, TimesFM, Moirai, TimeGPT) against classical and ML baselines on energy and sports datasets."*
- *"Implemented walk-forward CV, Diebold-Mariano significance testing, EnbPI conformal intervals, and MinT hierarchical reconciliation across 12+ models."*
- *"Deployed Flask + Jinja2 dashboard with HTMX-driven interactive comparison UI; full CI/CD with weekly automated benchmark re-runs."*

### 16.3 Interjú „elevator pitch" (60 sec)
> *„ChronoForge egy time-series forecasting benchmark, amit azért építettem, hogy meg tudjam ítélni: a 2024–2026-os foundation modellek — Chronos, TimesFM, Moirai — tényleg lecserélik-e a klasszikus baseline-okat. Két domain-en, energiapiacon és NHL-meccsadaton mértem őket walk-forward CV-vel, Diebold-Mariano teszttel és EnbPI conformal intervals-szel. Az eredmény árnyalt: a foundation modellek nyernek cold-start és regime-shift szcenárióban, de LightGBM tuned 100× gyorsabb és <7% MASE penalty-vel hozza ugyanazt stabil regime-en. A teljes pipeline reprodukálható egy `docker compose up`-pal, és egy Flask dashboard-on élőben kipróbálható."*

---

## 17. Költségbecslés

| Tétel | Költség / hó | Megjegyzés |
|-------|-------------:|------------|
| GitHub | $0 | Public repo |
| MLflow self-host | $0 | Docker container |
| Fly.io / Render free tier | $0 | Cold start vállalva |
| Hosting upgrade (opcionális) | $5–10 | Always-on |
| Vast.ai GPU bérlés (eval-okhoz) | $3–10 / eval run | RTX 4090 ~$0.4/h, 5–25h/run |
| TimeGPT credits (opcionális) | $0 (free tier) → $20 | 1000 forecast / hó free |
| Domain (opcionális) | $1 / hó | chronoforge.dev |
| **Összesen MVP-hez** | **$0–15 / hó** | |

---

## 18. Továbbfejlesztési lehetőségek

### Phase 2 (post-MVP)
- **Foundation modell fine-tuning** LoRA-val (Chronos-bolt mini → custom domain).
- **Ensemble strategies**: stacking, weighted average tanult súlyokkal.
- **Multi-horizon joint optimization** (nem direct, nem recursive — joint).
- **Probabilisztikus reconciliation** (Panagiotelis et al. 2023).
- **Online learning**: TFT/N-BEATS incremental retraining új adatra.

### Phase 3 (kutatási irány)
- **TimeGPT-szintű custom foundation model** kis méretben pretraining-elve magyar energiapiacra (transfer learning paper-szintű kísérlet).
- **Causal feature attribution** SHAP-pal idősoros modellen.
- **Counterfactual scenarios**: „mi lett volna ha a gáz ár nem ugrik?" (causal inference + forecasting).

### Integrációs lehetőségek
- **Hockey platformmal integrálás**: NHL meccsstatisztika-forecast komponensét beépíteni a meglévő YOLOv12 platformba mint „következő meccs predikció" widget.
- **Hitelminősítő szoftverhez**: ügyfél cash-flow forecasting modulként.

---

## 🎯 Kezdő lépések — másold be most

```powershell
cd f:\MLProjects\ChronoForge

# Repo + uv
git init
uv init --package chronoforge --python 3.11

# Core deps
uv add polars duckdb mlflow "hydra-core>=1.3" "pydantic>=2.6" httpx prefect
uv add "statsforecast>=1.7" "mlforecast>=0.13" "neuralforecast>=1.7" lightgbm
uv add "chronos-forecasting>=1.5"   # foundation #1
uv add "timesfm>=2.0"                # foundation #2
uv add "uni2ts>=1.2"                 # Moirai
uv add "mapie>=0.9" "hierarchicalforecast>=0.4"
uv add flask "jinja2>=3.1" plotly

# Dev
uv add --dev pytest ruff mypy pre-commit dvc
pre-commit install

# Skeleton
mkdir src\chronoforge\{ingestion,storage,features,models,evaluation,postprocess,pipelines,webapp}
mkdir config\{data,model,experiment}
mkdir notebooks tests data\{raw,curated,features}

# Első futás cél: Naive + SeasonalNaive baseline szintetikus adaton
# → Sprint 0 vége
```

---

## 📚 Hivatkozott források és olvasnivaló

- **Chronos paper**: Ansari et al. 2024 — "Chronos: Learning the Language of Time Series" (arXiv:2403.07815)
- **TimesFM paper**: Das et al. 2024 — "A decoder-only foundation model for time-series forecasting" (Google)
- **Moirai paper**: Woo et al. 2024 — "Unified Training of Universal Time Series Forecasting Transformers" (Salesforce)
- **Conformal Prediction for TS**: Xu & Xie 2021 — "Conformal prediction interval for dynamic time-series" (EnbPI)
- **MinT**: Wickramasuriya, Athanasopoulos, Hyndman 2019 — "Optimal Forecast Reconciliation"
- **Forecasting book**: Hyndman & Athanasopoulos — *Forecasting: Principles and Practice* (3rd ed., otexts.com/fpp3)
- **Nixtla blog**: nixtla.io/blog (kiváló gyakorlati posztok)

---

*Készen áll a ChronoForge — most már csak építeni kell. 🔥*
