# ChronoForge — Rendszerdokumentáció (Magyar)

## Mi ez az alkalmazás?

A **ChronoForge** egy end-to-end idősoros előrejelzési platform, amely head-to-head összehasonlítást végez **13 különböző modell** között: a legújabb AI foundation modellek (Chronos, TimesFM, Moirai, TimeGPT) és a klasszikus gépi tanulási megoldások (LightGBM, N-BEATS, TFT, AutoARIMA stb.) között.

Az elsődleges felhasználási terület az **európai villamosenergia-piaci ár-előrejelzés** (ENTSO-E day-ahead árak, HU/DE/AT piacok), másodlagosan NHL meccsstatisztikák idősorként.

---

## Architektúra

```
┌──────────────────────────────────────────────────────────┐
│                  Adatforrások                            │
│   ENTSO-E API      Open-Meteo API       NHL API          │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│              Ingestion Layer (Prefect)                   │
│  Óránkénti ár- és időjárásadatok letöltése,              │
│  schema-validáció (Pydantic), hibatűrő retry             │
└─────────────────────────┬────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────┐
│              Storage Layer (DuckDB)                      │
│  prices · weather_hourly · nhl_games                     │
│  forecasts · model_metrics                               │
└──────────┬──────────────────────┬────────────────────────┘
           ▼                      ▼
┌──────────────────┐   ┌──────────────────────────────────┐
│  Feature Engine  │   │          Model Zoo               │
│  (Polars)        │   │  13 modell egységes BaseForecaster│
│  Lag, rolling,   │   │  interfészen keresztül           │
│  időjárás exog   │   └──────────────┬───────────────────┘
└──────────────────┘                  ▼
                       ┌──────────────────────────────────┐
                       │  Postprocessing                  │
                       │  Conformal predikció (MAPIE)     │
                       │  Hierarchikus reconciliation      │
                       │  (MinT – Nixtla)                 │
                       └──────────────┬───────────────────┘
                                      ▼
                       ┌──────────────────────────────────┐
                       │  MLflow Artifact Store           │
                       │  Metrikák, model registry        │
                       └──────────────┬───────────────────┘
                                      ▼
                       ┌──────────────────────────────────┐
                       │  Flask Webapp                    │
                       │  Dashboard · Forecast · Compare  │
                       │  Leaderboard · REST API          │
                       └──────────────────────────────────┘
```

---

## Komponensek részletesen

### 1. Adatforrások

| Forrás | Tartalom | API kulcs |
|--------|----------|-----------|
| ENTSO-E Transparency Platform | Day-ahead villamos energia árak (€/MWh), óránkénti felbontás, HU/DE/AT piacok | Igen (ingyenes regisztráció) |
| Open-Meteo | Óránkénti időjárás: hőmérséklet, szélsebesség, napsugárzás, felhőzet — Budapest/Berlin/Bécs | Nem — teljesen ingyenes |
| NHL API | Csapat- és játékosstatisztikák, meccseredmények | Nem |

### 2. Ingestion Layer

A `src/chronoforge/ingestion/` könyvtár tartalmazza az adatletöltő klienseket:
- `entsoe.py` — ENTSO-E REST API kliens, `entsoe-py` könyvtáron alapul, exponenciális backoff retry-val
- `weather.py` — Open-Meteo archív és előrejelzési API (aszinkron, `httpx`-szel)
- `nhl.py` — NHL statisztikák letöltése

Az orchestrációt **Prefect** végzi (`pipelines/ingest_flow.py`): naponta fut, frissíti az összes piacot és helyszínt.

### 3. Storage Layer (DuckDB)

Minden adat egyetlen **DuckDB** fájlban tárolódik (`data/curated/chronoforge.duckdb`). A séma öt táblából áll:

| Tábla | Tartalom |
|-------|----------|
| `prices` | Villamos energia day-ahead árak (timestamp, market, price_eur_mwh) |
| `weather_hourly` | Időjárásadatok (timestamp, location, temperature_2m, wind_speed_10m, …) |
| `nhl_games` | NHL meccseredmények és statisztikák |
| `forecasts` | Modell-előrejelzések (run_at, model_name, market, y_hat, lower_90, upper_90) |
| `model_metrics` | Kiértékelési metrikák (MASE, sMAPE, 90% coverage, p95 latencia) |

Az upsert logika idempotens: ismételt futtatás nem hoz létre duplikátumot.

### 4. Feature Engine

A `src/chronoforge/features/` Polars-alapú feature transformation pipeline-t valósít meg:
- **Lag feature-ök**: 1, 2, 24, 48, 168 órás késleltetések
- **Rolling statisztikák**: mozgóátlag, szórás, min/max ablakokkal
- **Időjárás exogén változók**: hőmérséklet + szél join a prices táblával
- **Naptár feature-ök**: óra, hét napja, hétvége, ünnepnap, hónap

### 5. Model Zoo

Egységes `BaseForecaster` interfész (`models/base.py`):

```python
class BaseForecaster:
    def fit(self, train: pl.DataFrame) -> None: ...
    def predict(self, horizon: int, exog_future=None) -> ForecastResult: ...
```

A `ForecastResult` dataclass tartalmazza a pontbecslést, quantile intervallumokat, modell nevét és az inference latenciát.

**13 implementált modell:**

| Kategória | Modellek |
|-----------|---------|
| Baseline | Naïve, Seasonal Naïve (24h) |
| Statisztikai | AutoARIMA, AutoETS |
| Gépi tanulás | LightGBM |
| Deep Learning | N-BEATS, N-HiTS, PatchTST, TFT |
| Foundation modellek | Chronos (Amazon), TimesFM (Google), Moirai (Salesforce), TimeGPT (Nixtla) |

A modell registry lazy-loading elvén működik: a nehéz foundation modellek (GB-os súlyok) csak az első híváskor töltődnek be memóriába, `lru_cache`-sel.

### 6. Postprocessing

- **Conformal Prediction (MAPIE)**: distribuciófüggetlen, kalibrált 90%-os predikciós intervallumok — nem heurisztikus ±2σ, hanem coverage-garantált.
- **Hierarchikus Reconciliation (MinT)**: a Nixtla `hierarchicalforecast` könyvtár MinT algoritmusa összehangolt előrejelzéseket készít piac-hierarchián keresztül.

### 7. Evaluation Framework

- **Walk-forward cross-validation**: sktime `ExpandingWindowSplitter` — nem data leakage
- **Diebold-Mariano teszt** (`evaluation/diebold_mariano.py`): statisztikailag szignifikáns modellkülönbség tesztelése
- **MCB (Multiple Comparison with the Best) plot**: Demšar-féle rangsor-diagram
- **Metrikák**: MASE, sMAPE, 90% coverage, p95 inference latencia

### 8. Flask Webapp

Négy fő oldal, Blueprint-alapú szerkezet:

| Oldal | URL | Funkció |
|-------|-----|---------|
| Dashboard | `/` | Legfrissebb előrejelzés chartja + leaderboard táblázat |
| Forecast | `/forecast` | Modell és piac kiválasztása, HTMX-alapú élő chart |
| Compare | `/compare` | Több modell overlay chart-on egyszerre |
| Leaderboard | `/leaderboard` | MASE/sMAPE rangsor, időablak-szűrővel (7/14/30/90 nap) |

REST API:

| Végpont | Módszer | Leírás |
|---------|---------|--------|
| `/api/healthz` | GET | Egészségellenőrzés |
| `/api/forecast` | POST | Előrejelzés futtatása modell+piac+horizont alapján |
| `/api/models` | GET | Elérhető modellek listája |

---

## Technológiai stack

### Backend
| Technológia | Verzió | Szerep |
|-------------|--------|--------|
| Python | 3.11 | Fő nyelv |
| Flask | 3.x | Web framework (app factory pattern) |
| DuckDB | 1.0+ | Beágyazott analitikai adatbázis |
| Polars | ≥1.0 | Adatmanipuláció (Pandas alternatíva, 5-10× gyorsabb) |
| MLflow | 2.x | Experiment tracking és model registry |
| Prefect | 2.x | Pipeline orchestráció |
| Pydantic | v2 | Schema validáció |
| MAPIE | ≥0.9 | Conformal prediction |

### Modellek
| Technológia | Szerep |
|-------------|--------|
| chronos-forecasting | Amazon Chronos T5-alapú foundation modell |
| uni2ts (Moirai) | Salesforce masked encoder foundation modell |
| timesfm | Google decoder-only foundation modell |
| neuralforecast | N-BEATS, N-HiTS, TFT, PatchTST |
| statsforecast | AutoARIMA, AutoETS |
| mlforecast + lightgbm | LightGBM wrapper idősoros lag feature-ökkel |

### Frontend
| Technológia | Szerep |
|-------------|--------|
| Jinja2 | Server-side HTML templating |
| Tailwind CSS | Utility-first CSS framework (CDN) |
| HTMX | Dinamikus UI frissítés JS nélkül |
| Plotly.js | Interaktív idősor-grafikonok (zoom, hover) |

### Infrastruktúra
| Technológia | Szerep |
|-------------|--------|
| uv | Python csomagkezelő |
| Docker + docker-compose | Konténerizáció |
| GitHub Actions | CI/CD |

---

## Adatfolyam — egy forecast kérés életciklusa

```
1. POST /api/forecast  {model: "lgbm", market: "HU", horizon: 24}
          │
          ▼
2. Validáció (horizont: 1–168, lookback: 24–8760)
          │
          ▼
3. Modell betöltése registry-ből (lazy import + lru_cache)
          │
          ▼
4. DuckDB lekérdezés: utolsó N óra ára (fetch_history)
          │
          ▼
5. model.fit(history) → model.predict(horizon)
          │
          ▼
6. ForecastResult → upsert_forecasts(con, df) → DuckDB
          │
          ▼
7. JSON válasz: {predictions, quantiles, elapsed_sec}
```

---

## Lokális indítás

```powershell
# Webapp indítása
F:\MLProjects\ChronoForge\.venv\Scripts\python.exe -m flask `
  --app "chronoforge.webapp.app:create_app()" run --debug --port 5001

# Időjárás-adat backfill (API kulcs nem kell)
python -m chronoforge.pipelines.ingest_flow  # weather tasks futnak

# Energiaár-adat betöltése (ENTSO-E API kulcs szükséges)
$env:ENTSOE_API_KEY="<kulcs>"
python -m chronoforge.pipelines.ingest_flow
```

---

## Tesztek futtatása

```powershell
# Unit tesztek (73 sprint 1-7 + 50 sprint 8 = 123 teszt összesen)
.venv\Scripts\python -m pytest tests/unit -v

# Csak webapp tesztek
.venv\Scripts\python -m pytest tests/unit/test_webapp.py -v
```
