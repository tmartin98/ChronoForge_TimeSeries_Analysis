# 06 — Sprint 2: Feature Engineering & EDA

> **Status**: not-started
> **Becsült munkamennyiség**: ~12 óra
> **Előfeltétel**: [05_sprint1_ingestion.md](05_sprint1_ingestion.md)

---

## 🎯 Cél

Training-ready feature táblákat építeni Polars-szal, EDA-t végrehajtani (stacionaritás, szezonalitás, autokorreláció), kiszűrni outlier-eket.

## 📋 Előfeltételek

- DuckDB-ben `prices` és `weather` tábla feltöltve (Sprint 1 DoD).

---

## 🪜 Lépések

### 1. Calendar features
`src/chronoforge/features/calendar.py`:
```python
import polars as pl
import holidays

def add_calendar(df: pl.DataFrame, country: str = "HU") -> pl.DataFrame:
    hu_holidays = holidays.country_holidays(country)
    return df.with_columns([
        pl.col("timestamp").dt.hour().alias("hour"),
        pl.col("timestamp").dt.weekday().alias("dow"),
        pl.col("timestamp").dt.month().alias("month"),
        (pl.col("timestamp").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        pl.col("timestamp").dt.date().map_elements(
            lambda d: int(d in hu_holidays), return_dtype=pl.Int8
        ).alias("is_holiday"),
    ])
```

Bonus: **Fourier features** napi/heti szezonalitásra:
```python
import numpy as np
df.with_columns([
    (2*np.pi*pl.col("hour")/24).sin().alias("hour_sin"),
    (2*np.pi*pl.col("hour")/24).cos().alias("hour_cos"),
    # heti
    (2*np.pi*pl.col("dow")/7).sin().alias("dow_sin"),
])
```

### 2. Lag + rolling features
`src/chronoforge/features/lag.py`:
```python
def add_lags(df: pl.DataFrame, target_col: str, lags: list[int]) -> pl.DataFrame:
    return df.with_columns([
        pl.col(target_col).shift(L).over("market").alias(f"lag_{L}h")
        for L in lags
    ])

def add_rolling(df: pl.DataFrame, target_col: str, windows: list[int]) -> pl.DataFrame:
    return df.with_columns([
        pl.col(target_col).shift(1).rolling_mean(W).over("market").alias(f"roll_mean_{W}h")
        for W in windows
    ] + [
        pl.col(target_col).shift(1).rolling_std(W).over("market").alias(f"roll_std_{W}h")
        for W in windows
    ])
```
**Ajánlott lag-ek**: `[1, 24, 48, 168]` (1h, 1d, 2d, 1w).
**Ajánlott windows**: `[24, 168]`.

### 3. Weather join
`src/chronoforge/features/weather_join.py`:
```python
def join_weather(prices: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    return prices.join(weather, on="timestamp", how="left").with_columns([
        # Forward fill rövid hiányokra
        pl.col("temp_c").interpolate(),
        pl.col("wind_speed_ms").interpolate(),
    ])
```
⚠️ **Future leakage warning**: ha production-ben forecastolsz, a `weather` itt **forecast** legyen, nem observed!

### 4. EDA notebook (`notebooks/01_data_exploration.ipynb`)

Tartalom:
1. **Time series plot** market-enként, 2018–2025.
2. **Distribution**: histogram, boxplot, log scale check.
3. **Missingness**: hiányzó órák % market-enként.
4. **Outliers**: IQR-en kívüli értékek (energiakrízis 2022 → ne dobd el!).
5. **Seasonality decomposition**: STL daily + weekly + yearly komponensek.
6. **ACF / PACF** plot — milyen lag-ek szignifikánsak?
7. **ADF stationarity test** (Augmented Dickey-Fuller).
8. **Spectral analysis** (FFT) — domináns frekvenciák.
9. **Cross-correlation** time × weather.

### 5. Outlier handling stratégia

| Outlier típus | Stratégia |
|--------------|-----------|
| Negatív árak (renewable surplus) | **Tartsd meg** — valós piaci jelenség |
| > €1000/MWh spike (2022 krízis) | **Tartsd meg + regime flag oszlop** |
| Null / -9999 sentinel | Interpoláció max 3h-ra; nagyobb gap → drop |

### 6. Train/test split definíció
```python
TRAIN_END = "2024-12-31"
VAL_START = "2025-01-01"; VAL_END = "2025-09-30"
TEST_START = "2025-10-01"; TEST_END = "2025-12-31"
```
**Test = post-2024** — ezzel mitigáljuk a foundation model leakage rizikót.

### 7. Feature table materializálás
```python
features_df.write_parquet("data/features/energy_features.parquet")
```
DVC track.

### 8. EDA report export
```powershell
uv run jupyter nbconvert notebooks/01_data_exploration.ipynb --to html --output-dir reports/eda/
```

---

## ✅ Definition of Done

- [ ] `data/features/energy_features.parquet` létezik, nincs benne null a target oszlopban.
- [ ] EDA notebook lefut hibátlanul end-to-end.
- [ ] `reports/eda/01_data_exploration.html` generálva.
- [ ] STL dekompozíció plotok mentve `reports/eda/figures/`-be.
- [ ] Train/val/test split timestamp-ek dokumentálva config-ban.

---

## ✨ Előnyök

- **Polars** = blazing fast lag/rolling.
- **Fourier features** segítenek a lineáris modelleknek (LightGBM-nek is) szezonalitást fogni.
- **EDA notebook** = portfolio asset! Mutatja a domain understanding-et.

## ⚠️ Hátrányok / mire figyelj

- **Lag features** + walk-forward CV interakció → mindig **only past data** a feature-ben! A `.shift(1)` előtt szükséges, hogy ne legyen target leakage.
- **Rolling stats** ugyanígy: `shift(1)` után rolling, nem előtte.
- **Holiday calendar** ország-specifikus — HU és DE eltér.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| **Target leakage** lag/rolling-on keresztül | Explicit `.shift(1)` minden rolling előtt; unit teszt: legyen NaN az első sorokban |
| **Time zone DST** ugrás (március/október) | UTC-ben dolgozz, csak presentation-kor konvertálj |
| **Open-Meteo NULL** missing data | Interpoláció + drop ha > 3h gap |
| **Energy crisis 2022** torzítja a stats-ot | Regime-flag, robust z-score |

---

## 🔗 Következő lépés

→ [07_sprint3_baselines.md](07_sprint3_baselines.md)
