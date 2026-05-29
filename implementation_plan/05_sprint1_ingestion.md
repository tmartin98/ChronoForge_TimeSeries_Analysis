# 05 — Sprint 1: Data Ingestion

> **Status**: not-started
> **Becsült munkamennyiség**: ~15 óra
> **Előfeltétel**: [04_sprint0_setup.md](04_sprint0_setup.md)

---

## 🎯 Cél

Letölteni minden szükséges raw adatot (ENTSO-E energia, Open-Meteo időjárás, NHL meccsek), validálni, idempotensen DuckDB-be tölteni, Prefect flow-ba szervezni.

## 📋 Előfeltételek

- ENTSO-E account regisztrálva, API token elérhető.
- Sprint 0 DoD teljesítve.

---

## 🪜 Lépések

### 1. ENTSO-E client
`src/chronoforge/ingestion/entsoe.py`:
```python
from entsoe import EntsoePandasClient
import polars as pl
from datetime import datetime

def fetch_day_ahead(market: str, start: datetime, end: datetime,
                     api_key: str) -> pl.DataFrame:
    client = EntsoePandasClient(api_key=api_key)
    df_pd = client.query_day_ahead_prices(market, start=start, end=end)
    return pl.from_pandas(df_pd.reset_index()).rename({
        "index": "timestamp", 0: "price_eur_mwh"
    })
```

### 2. Pydantic schema
```python
from pydantic import BaseModel
from datetime import datetime
class PriceRow(BaseModel):
    timestamp: datetime
    market: str
    price_eur_mwh: float
```

### 3. DuckDB idempotens upsert
`src/chronoforge/storage/duckdb_io.py`:
```python
import duckdb
def upsert_prices(con: duckdb.DuckDBPyConnection, df: pl.DataFrame):
    con.register("staging", df.to_arrow())
    con.execute("""
        INSERT INTO prices SELECT * FROM staging
        ON CONFLICT (timestamp, market) DO UPDATE SET
            price_eur_mwh = excluded.price_eur_mwh,
            ingested_at   = excluded.ingested_at
    """)
```

### 4. Open-Meteo client
`src/chronoforge/ingestion/weather.py`:
```python
import httpx
async def fetch_weather(lat: float, lon: float, start: str, end: str) -> pl.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": "temperature_2m,wind_speed_10m,shortwave_radiation,cloudcover"}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.get(url, params=params)
    j = r.json()["hourly"]
    return pl.DataFrame(j).with_columns(pl.col("time").str.to_datetime())
```

### 5. NHL client
`src/chronoforge/ingestion/nhl.py`:
- `nhl-api-py` wrapper használata.
- Game-by-game stat-ok: home/away score, shots, xG (MoneyPuck join).

### 6. Prefect flow
`src/chronoforge/pipelines/ingest_flow.py`:
```python
from prefect import flow, task

@task(retries=3, retry_delay_seconds=60)
def ingest_entsoe(market, start, end): ...

@flow(name="daily-ingest")
def daily_ingest_flow():
    for mkt in ["HU", "DE", "AT"]:
        ingest_entsoe(mkt, yesterday(), today())
    ingest_weather("budapest", ...)
```

### 7. Backfill script
```powershell
uv run python -m chronoforge.pipelines.backfill --start 2018-01-01 --end 2025-12-31
```

### 8. Great Expectations data quality
- `prices.price_eur_mwh` between -500 and 4000 (energiakrízis kezelés!).
- `timestamp` strictly increasing per market.
- No nulls in `price_eur_mwh`.
- Hourly continuity: ne legyen gap > 3 óra.

### 9. DVC tracking
```powershell
dvc add data\raw\entsoe
dvc add data\raw\weather
dvc add data\raw\nhl
git add data\raw\*.dvc .gitignore
```

### 10. Unit tesztek
- Mock httpx response → parse helyes.
- Pydantic validation panaszkodik invalid input-ra.
- DuckDB upsert idempotens: kétszer futtatva ugyanaz az eredmény.

---

## ✅ Definition of Done

- [ ] `python -m chronoforge.pipelines.ingest_flow` lefut hibátlanul.
- [ ] DuckDB-ben `SELECT COUNT(*) FROM prices WHERE market='HU'` > 60 000.
- [ ] Great Expectations checkpoint zöld.
- [ ] DVC commit-olva.
- [ ] Unit + integration tesztek zöldek.

---

## ✨ Előnyök

- **Idempotens** ingestion → bármikor újra futtatható.
- **Async** weather fetcher → gyors backfill.
- **Validation early** → garbage in, garbage out elkerülve.
- **DVC** → reproducible adat-snapshot.

## ⚠️ Hátrányok / figyelmeztetések

- ENTSO-E backfill **lassú** (rate limit) — futtasd egyszer, mentsd.
- Open-Meteo archive API csak 5 napos lag-gal van naprakész.
- NHL API undocumented, törhet — pin verziót!

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| ENTSO-E rate limit / 429 | Exponenciális backoff (`tenacity`), chunked requests (1 hónap/call) |
| HUPX CSV format változik | Schema validation fail-fast + alert |
| Open-Meteo `archive-api` vs. `forecast-api` keverése | Külön függvények, **production NEM archive-ot** használ! |
| NHL season gap (COVID 2020) | Explicit handling, gap-marker oszlop |
| **Time zone bug** (CET vs. UTC vs. local) | **Mindent UTC-ben tárolj**, csak view-ban konvertálj |

---

## 🔗 Következő lépés

→ [06_sprint2_features.md](06_sprint2_features.md)
