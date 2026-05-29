# 14 — Rizikó Regiszter (teljes, sprint-független)

> **Status**: live document — frissítsd, amikor új rizikó felmerül
> **Olvasási idő**: ~15 perc
> **Cél**: minden ismert rizikó egy helyen, valószínűség/hatás/mitigáció táblával

---

## 🔴 Top 5 — proaktívan kezeld

| # | Rizikó | Mitigáció |
|---|--------|-----------|
| 1 | **Scope creep** — „még ezt is hozzáteszem" → soha nem deploy | MVP scope szigorú: 4 modell × 1 dataset előbb. Hét végén release. |
| 2 | **Foundation model adat-leakage** — pretrain corpus átfedés | Csak **post-2024** holdout. Dokumentáld a rizikót a riportban. |
| 3 | **GPU hiánya** lassítja a fejlesztést | vast.ai RTX 4090 ~$0.4/h, Colab Pro fallback. ONNX export inference-re. |
| 4 | **Library verzió-konfliktus** (chronos vs. neuralforecast vs. transformers) | Pin verziók `uv.lock`. Worst case: külön Docker image per modell. |
| 5 | **Time zone bug** — CET/UTC keveredés a teljes pipeline-on át | UTC-ben tárolj mindent. Presentation-kor konvertálj. Unit teszt: DST-ugrás. |

---

## 📊 Teljes rizikó tábla

| # | Rizikó | Valószínűség | Hatás | Mitigáció | Sprint |
|---|--------|:----:|:----:|-----------|:----:|
| **R1** | **Foundation modell adat-leakage** — Chronos/TimesFM pretraining adatában szerepelhetnek public benchmarkok (M4, ETT, electricity hourly) | **Magas** | Magas | (a) **Post-2024 adatot** használj. (b) Dokumentáld a leakage-kockázatot. (c) Privát/scraped dataset preferált. | 5, 7 |
| **R2** | **GPU hiánya** (Chronos-Large ~700M param, TFT training) | Magas | Közepes | (a) CPU inference Chronos-**Small** (46M). (b) Colab Pro / vast.ai. (c) ONNX export. | 4, 5 |
| **R3** | **TimeGPT API költség** kontrollálatlan | Közepes | Közepes | (a) Hard cap a request count-ra. (b) Cache forecastokat. (c) Opcionális egész integráció. | 5 |
| **R4** | **ENTSO-E API rate limit / outage** | Közepes | Közepes | (a) Exponenciális backoff (`tenacity`). (b) Local Parquet cache. (c) Backup: EIA US, Kaggle Spanish electricity. | 1 |
| **R5** | **Modell-mátrix komplexitás** túlnő (12+ × 2 × HPO) → soha nem kész | **Magas** | Magas | (a) MVP: 4 modell × 1 dataset. (b) Incremental release. (c) Foundation modellek zero-shot only MVP-ben. | minden |
| **R6** | **Reprodukálhatóság törik** — library API breaking changes | Magas | Közepes | (a) Pin verziók (`uv.lock`). (b) Docker image hash. (c) `tests/test_smoke.py` minden modellre. | minden |
| **R7** | **Statisztikai szignifikancia hiánya** — kevés test fold | Közepes | Közepes | (a) Min. 90 walk-forward origins. (b) Block bootstrap CI. (c) Több dataseten replikálni. | 7 |
| **R8** | **Conformal prediction nem-stacioner adaton mis-calibrated** | Közepes | Közepes | (a) **EnbPI** módszer (TS-aware). (b) Rolling coverage monitoring. (c) Adaptive Conformal Inference fallback. | 6 |
| **R9** | **Hierarchikus reconciliation** kovariancia-mátrix nem invertálható | Közepes | Alacsony | (a) `mint_shrink` regularizáció. (b) Diagonal fallback. (c) BottomUp safety net. | 6 |
| **R10** | **Webapp cold start** lassú ingyenes tieren | Magas | Alacsony | (a) Model preload background. (b) Eager warmup at startup. (c) Webapp-on csak kis modellek. | 8, 9 |
| **R11** | **Library kompatibilitás** (`neuralforecast` vs. `chronos` vs. `transformers`) | Közepes | Magas | (a) Pin verziók. (b) Külön uv environment per modell. (c) Docker per-model extreme case. | 0, 3, 4, 5 |
| **R12** | **Scope creep** | **Nagyon magas** | Magas | (a) MVP definíció szigorú. (b) Hét végén release "good enough". (c) Backlog file. | minden |
| **R13** | **Időjárás future leakage** — production-ben nem ismerjük az aktuális temp-t | Közepes | Magas | (a) Csak weather **forecast** (Open-Meteo Forecast API). (b) Vagy lag-elt időjárás. | 2 |
| **R14** | **MLflow self-host** mérete elszáll | Alacsony | Alacsony | (a) Csak final model artifact. (b) Cleanup script. | minden |
| **R15** | **Etikai/legal** — kripto forecast pénzügyi döntéshez | Közepes (crypto only) | Magas | (a) Disclaimer. (b) "Not financial advice". (c) Energiapiac featureld. | 1, 9 |
| **R16** | **Target leakage** lag/rolling-on keresztül | Magas | Magas | Explicit `.shift(1)` minden rolling előtt. Unit teszt: NaN első sorokban. | 2 |
| **R17** | **DuckDB concurrent write** crash | Alacsony | Közepes | Single-writer Prefect. Ne két flow írjon egyszerre. | 1 |
| **R18** | **Time zone DST** ugrás | Magas | Közepes | **UTC mindenhol**. Csak view-ban konvertálj. | 1, 2 |
| **R19** | **PyTorch nondeterminizmus** — nem bit-exact reprodukció | Magas | Alacsony | `seed_everything(42)`, de ne ígérj exact match. Dokumentáld. | 4, 5 |
| **R20** | **HuggingFace gated model** rate limit / 401 | Közepes | Közepes | `huggingface-cli login`. Cache `~/.cache/huggingface/`. | 5 |
| **R21** | **Quantile crossing** (q05 > q50 LightGBM-nél) | Közepes | Alacsony | Post-process: `np.sort(quantiles, axis=0)`. | 3 |
| **R22** | **CUDA OOM** TFT/Moirai training | Közepes | Közepes | Batch size csökkentés, gradient accumulation, mixed precision. | 4, 5 |
| **R23** | **Loss NaN** training közben | Közepes | Közepes | Gradient clipping (`gradient_clip_val=1.0`), LR csökkentés, robust scaler. | 4 |
| **R24** | **WeasyPrint Windows** install nehézkes | Közepes | Alacsony | PDF-generálás Docker-ben. Vagy `markdown-pdf` Node alternatíva. | 7 |
| **R25** | **Live URL down interjú napján** | Alacsony | Magas | Lokál Docker compose backup, screen-share fallback. | 9 |
| **R26** | **Adat scraping legal** (NHL, MoneyPuck) | Alacsony | Közepes | Personal-use only. Attribute source. Ne hostolj raw data-t public-on. | 1 |
| **R27** | **MAPIE / Polars frikció** | Közepes | Alacsony | Adapter határon `to_pandas()`. | 6 |
| **R28** | **Flask sync blocking** foundation inference-en | Magas | Közepes | LRU cache modell. Gunicorn 2+ worker. Webapp csak kis modellek. | 8 |
| **R29** | **Cold start free tier** Fly.io/Render | Magas | Alacsony | UptimeRobot ping. Warm-up at startup. | 9 |
| **R30** | **Reproducibility CI ≠ local** | Közepes | Közepes | `uv sync --frozen`. Docker-ben futtass minden release-t. | 0, 9 |

---

## 🛡️ Mitigation strategies — top kategóriák

### Adat-leakage (R1, R13, R16)
- **Post-2024 holdout** kötelező a foundation modellekhez.
- **`.shift(1)`** minden rolling/lag feature előtt.
- **Weather forecast API** (nem archive) production-ben.

### Reprodukálhatóság (R6, R11, R19, R30)
- `uv.lock` committed.
- `tests/test_smoke.py` minden modellre.
- Docker image SHA-jelölt release.
- Random seed minden trainingnek loggolva.

### Compute / cost (R2, R3, R10, R22)
- vast.ai bérlés ad-hoc.
- Foundation modellek csak offline batch eval (live webapp csak kis).
- Free tier cold start vállalva, ping monitor.

### Scope (R5, R12)
- **MVP: 4 modell × 1 dataset.** Mindent ezután iterálj.
- Hetente force-release ("good enough is better than perfect").
- `BACKLOG.md` file — ide kerül minden ötlet, nem inline implementáció.

---

## 📅 Rizikó-review cadence

- **Sprint elején** (15 perc): top 5 review, mitigation update.
- **Sprint végén** (5 perc): mit tanultunk, új rizikó?
- **Project közepén** (Sprint 5 után): teljes regiszter audit.

---

## 🔗 Visszacsatolás

A sprint-task fájlok mindegyikében van egy "Sprint-specifikus rizikók" szekció, ami **csak az ott releváns** rizikókat emeli ki. Itt találod meg az **összest**, projekt-szinten.
