# ChronoForge — Implementation Plan (task breakdown)

A teljes [`IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) szétbontva kezelhető, sprintenként végrehajtható task-okra. Minden fájl **önállóan olvasható**: tartalmazza a célt, előfeltételeket, lépéseket, előnyöket, hátrányokat, rizikókat és a Definition of Done-t.

## 📂 Task index

### Alapozás (olvasd el először)
| # | Fájl | Tartalom |
|---|------|----------|
| 00 | [00_overview.md](00_overview.md) | Executive summary, célok, sikerkritériumok |
| 01 | [01_use_case_and_data.md](01_use_case_and_data.md) | Use case választás, adatforrások |
| 02 | [02_architecture_hld.md](02_architecture_hld.md) | HLD diagram, mappastruktúra, adatmodell, sémák |
| 03 | [03_tech_stack.md](03_tech_stack.md) | Library választások, ADR-ek |

### Sprint-task-ok (chronológikus végrehajtási sorrend)
| # | Fájl | Sprint | Fókusz |
|---|------|:-----:|--------|
| 04 | [04_sprint0_setup.md](04_sprint0_setup.md) | 0 | Repo, CI, Docker skeleton |
| 05 | [05_sprint1_ingestion.md](05_sprint1_ingestion.md) | 1 | ENTSO-E, Open-Meteo, NHL ingestion |
| 06 | [06_sprint2_features.md](06_sprint2_features.md) | 2 | Feature engineering, EDA |
| 07 | [07_sprint3_baselines.md](07_sprint3_baselines.md) | 3 | Naive, ARIMA, ETS, LightGBM |
| 08 | [08_sprint4_deep_learning.md](08_sprint4_deep_learning.md) | 4 | N-BEATS, NHITS, TFT, PatchTST |
| 09 | [09_sprint5_foundation_models.md](09_sprint5_foundation_models.md) | 5 | Chronos, TimesFM, Moirai, TimeGPT |
| 10 | [10_sprint6_conformal_reconciliation.md](10_sprint6_conformal_reconciliation.md) | 6 | EnbPI conformal + MinT reconciliation |
| 11 | [11_sprint7_evaluation.md](11_sprint7_evaluation.md) | 7 | Eval framework, DM teszt, riport |
| 12 | [12_sprint8_webapp.md](12_sprint8_webapp.md) | 8 | Flask + Jinja2 dashboard |
| 13 | [13_sprint9_deployment.md](13_sprint9_deployment.md) | 9 | Deploy, demo, README polírozás |

### Keresztmetszeti (folyamatosan releváns)
| # | Fájl | Tartalom |
|---|------|----------|
| 14 | [14_risks_register.md](14_risks_register.md) | Teljes rizikó-regiszter, mitigációkkal |
| 15 | [15_models_pros_cons.md](15_models_pros_cons.md) | Modellenkénti előny/hátrány elemzés |
| 16 | [16_portfolio_packaging.md](16_portfolio_packaging.md) | README, CV bullets, demo, költségek |

## 🎯 Hogyan használd

1. **Olvasd el** a `00–03` alapozó dokumentumokat (kb. 30 perc).
2. **Tervezz** a `14` rizikó-regiszter alapján — melyeket kezeled proaktívan.
3. **Sprintenként** vidd végig a `04–13` task-okat. Mindegyik tartalmaz:
   - 🎯 Cél
   - 📋 Előfeltételek
   - 🪜 Lépések (numerikus, végrehajtható)
   - ✅ Definition of Done
   - ⚠️ Sprint-specifikus rizikók
   - 🔗 Releváns hivatkozások
4. **Tracking**: jelöld a fájl tetején a státuszt (`Status: not-started / in-progress / done`).
5. **Demo előtt** vidd végig a `16` portfolio-packaging checklist-et.

## 📊 Becsült teljes scope

- **Időtartam**: ~10 sprint (heti ~10 óra mellett)
- **Modellek**: 12+ head-to-head
- **Datasetek**: 2 (energia + NHL)
- **Költség**: $0–15/hó (MVP)

## 🔄 Visszakapcsolás a teljes dokumentumhoz

Ha valami nincs itt részletesen kifejtve, mindig megtalálod a [`../IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) megfelelő szekciójában.
