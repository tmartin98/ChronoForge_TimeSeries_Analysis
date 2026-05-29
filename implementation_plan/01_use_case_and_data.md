# 01 — Use Case választás és adatforrások

> **Status**: not-started
> **Olvasási idő**: ~15 perc
> **Előfeltétel**: [00_overview.md](00_overview.md)

---

## 🎯 Cél

Döntsük el **véglegesen**, melyik domain(eke)t fedjük le, milyen adatforrásokra építünk, és milyen scope-ot vállalunk be MVP-ben.

## 🏆 Végső javaslat

**Energiapiac (elsődleges) + NHL (másodlagos)** kombináció.

- **Energia** = „komoly üzleti use case", recruiter-friendly.
- **NHL** = „kreatív cross-project synergy" a meglévő hockey platformoddal.
- Két **eltérő karakterű** dataset → bemutatja, hogy a modellválasztás **domain-függő** (kulcs senior insight).

---

## 🇭🇺 Elsődleges use case: Magyar villamosenergia-piaci ár-előrejelzés (HUPX day-ahead)

| Szempont | Indoklás |
|----------|----------|
| **Adat-elérhetőség** | HUPX, ENTSO-E Transparency Platform — ingyenes, API-n elérhető, óránkénti felbontás |
| **Üzleti relevancia** | Energetikai cégek, traderek, ipari fogyasztók valós problémája |
| **Technikai gazdagság** | Erős szezonalitás (napi/heti/éves), exogén változók (időjárás, gáz ár), regime shiftek (2022 energiakrízis) |
| **Magyar kontextus** | Helyi munkaerőpiacon kiemelkedő (MVM, MOL, E.ON, MAVIR) |
| **Hosszú historikus adat** | 2010-től elérhető, >130k óra |
| **Predict difficulty** | Reálisan nehéz → demonstrálja, hogy nem trivial benchmarken csalsz |

### Előnyök
- Magyar HR-piacon „cég-releváns" projekt.
- Bőven elérhető adat, nyilvános licensz.
- Időjárási exogén változók = gazdag feature engineering opció.

### Hátrányok
- ENTSO-E API rate limited (lassú backfill).
- 2022 energiakrízis = regime shift, modell-kihívás (de ez akár előny is!).
- HUPX legacy CSV-k formátum-inkonzisztenciát mutathatnak.

---

## 🏒 Másodlagos use case: NHL meccs-statisztikák idősoros forecast

- **Téma**: csapat teljesítmény-metrikák (xG/meccs, Corsi%, PDO) idősorként → következő 5 meccs előrejelzése.
- **Hierarchikus aspektus**: liga → division → team → player szintű forecast reconciliation.
- **Bónusz**: integrálható a meglévő hockey platformoddal — **portfólió narratíva!**

### Előnyök
- Cross-project synergy a YOLOv12 hockey platformmal.
- „Sports analytics" trendi téma.
- Hierarchikus reconciliation **természetes** use case-t ad (MinT bemutatás).

### Hátrányok
- Kis számú observation per series (csapat × 82 meccs/szezon).
- Sok zaj (single-game variance nagy).
- Foundation modellek nem feltétlen erősek sparse adaton.

---

## ⚠️ Harmadlagos use case (csak ha extra kapacitásod van): Kripto

- **Pro**: könnyen elérhető (Binance/CCXT), modern.
- **Kontra**: financial TS → notoriously hard, könnyen overfit, hype-themed.
- **Csak akkor**, ha a portfolio crypto-affin álláshelyre megy.
- ⚠️ **Legal disclaimer kötelező** ha deploy-olsz.

---

## 📊 Adatforrások — elsődleges (energia)

| Forrás | URL / API | Tartalom | Licensz | Megjegyzés |
|--------|-----------|----------|---------|------------|
| **ENTSO-E Transparency** | `transparency.entsoe.eu` REST API (`entsoe-py` lib) | EU-szintű day-ahead árak, terhelés, generáció | Ingyenes, regisztráció kell | Backbone forrás |
| **HUPX** | `hupx.hu` napi CSV-k | Magyar day-ahead spot | Ingyenes letöltés | Cross-check ENTSO-E-vel |
| **MAVIR** | `mavir.hu` | Rendszerterhelés, generáció Magyarországon | Ingyenes | Exogén változó |
| **Open-Meteo** | `open-meteo.com` ingyenes API | Időjárás (hőmérséklet, szél, napsugárzás) | Ingyenes, no API key | **Forecast API** is van — production-ready! |
| **EIA (US backup)** | `eia.gov/opendata` | Ha EU adat nehézkes | Ingyenes, API key | Fallback option |

**Ajánlott setup**: 2018-01-01 → 2025-12-31 órás HU/DE/AT day-ahead árak + Open-Meteo időjárás Budapestre. **~70k sor**, manageable.

## 🏒 Adatforrások — másodlagos (NHL)

| Forrás | URL | Tartalom |
|--------|-----|----------|
| **NHL Stats API** | `api-web.nhle.com` (`nhl-api-py` Python wrapper) | Meccsek, lőtt gólok, statok |
| **MoneyPuck** | `moneypuck.com/data.htm` | xG, advanced stats CSV-k |
| **Hockey-Reference** | scrape | History 1917-től |
| **Natural Stat Trick** | NST scrape | Per-game team metrics |

**Ajánlott setup**: 2010–2025 közötti regular season, 32 csapat, ~30 meccs/csapat/szezon = **~150k team-game observation**.

---

## 🧪 Szintetikus adat (development)

Gyors iterációhoz generálj szintetikus AR(p) + szezonális + zaj idősort. Sose használd éles eval-hez!

```python
# tests/synthetic.py
import numpy as np

def synthetic_hourly(n_hours=8760, seasonal_period=24, ar_coef=0.7, noise_std=0.1, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    seasonal = np.sin(2*np.pi*t/seasonal_period) + 0.5*np.sin(2*np.pi*t/(seasonal_period*7))
    ar = np.zeros(n_hours)
    for i in range(1, n_hours):
        ar[i] = ar_coef * ar[i-1] + rng.normal(0, noise_std)
    return seasonal + ar + 0.001*t  # mild trend
```

---

## ⚠️ Adat-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| **Foundation model leakage** — public benchmark dataseteket (M4/M5/ETT) tartalmazhat a pretraining corpus | **Post-2024** adatot használj a holdout-on; ne hivatkozz pretrain-érintett benchmarkokra |
| **ENTSO-E rate limit** | Exponenciális backoff + local Parquet cache |
| **Weather future leakage** | Production-ben az időjárás-**forecastot** (Open-Meteo Forecast API) használd, NEM az observed-et |
| **HUPX format change** | Schema validáció Pydantic-kal, fail-fast |
| **NHL season gap** (off-season, COVID 2020) | Explicit handling, gap-aware split |

---

## ✅ Definition of Done (ehhez a döntéshez)

- [ ] Eldöntve a domain pár (energia + NHL ajánlott).
- [ ] ENTSO-E account regisztrálva, API key megvan.
- [ ] Open-Meteo endpoint kipróbálva (no key, csak GET).
- [ ] Kis pilot letöltés: 1 hét HU day-ahead + 1 hét Budapest weather → öröm vagy könny.
- [ ] Döntés dokumentálva a repo `docs/decisions/ADR-005-datasets.md`-ben.

---

## 🔗 Következő lépés

→ [02_architecture_hld.md](02_architecture_hld.md) az architektúra-tervhez.
