# 03 — Tech Stack döntések (ADR-ek)

> **Status**: not-started
> **Olvasási idő**: ~10 perc
> **Előfeltétel**: [02_architecture_hld.md](02_architecture_hld.md)

---

## 🎯 Cél

Minden library-választást **indokoltan**, **alternatívával** és **trade-offokkal** dokumentálni — interjún simán védhető legyen.

---

## 📦 Core ML libraries

| Library | Verzió (2026 stable) | Szerep | Indok |
|---------|---------------------|-------|-------|
| **chronos-forecasting** | `>=1.5` | Foundation #1 | Amazon Chronos T5-alapú, erős zero-shot baseline |
| **timesfm** | `>=2.0` | Foundation #2 | Google decoder-only TS LLM, hosszú context |
| **uni2ts** (Moirai) | `>=1.2` | Foundation #3 | Salesforce, masked encoder, multivariate + exog natív |
| **nixtla** | `>=0.6` | Foundation #4 (opcionális) | TimeGPT API client |
| **neuralforecast** | `>=1.7` | DL modellek | N-BEATS, NHITS, TFT, PatchTST egységes API |
| **statsforecast** | `>=1.7` | Statisztikai baseline | AutoARIMA, ETS, Theta — gyorsabb mint statsmodels |
| **mlforecast** | `>=0.13` | LightGBM TS wrapper | Lag features automatikus |
| **lightgbm** | `>=4.3` | Gradient boosting | Klasszikus ML baseline |
| **sktime** | `>=0.30` | CV splitterek | Egységes walk-forward CV |
| **MAPIE** | `>=0.9` | Conformal prediction | Split conformal, CV+, **EnbPI for TS** |
| **hierarchicalforecast** | `>=0.4` | Reconciliation | Nixtla MinT/OLS/WLS |

## 🗃️ Adat + infra

| Library | Indok |
|---------|-------|
| **Polars** | 5–10× gyorsabb Pandas-nál nagy TS-en, lazy eval |
| **DuckDB** | In-process analytical DB, parquet-natív, zero-overhead |
| **DVC** | Adat-verziókövetés, reprodukálhatóság |
| **MLflow** | Experiment tracking + model registry, ingyenes self-host |
| **Hydra** | Konfig management — több modell × több dataset combinatorikára kötelező |
| **Optuna** | HPO LightGBM/N-BEATS-hez (foundation modellt NEM tuningoljuk MVP-ben) |
| **Prefect 2.x** | Orchestration, ingestion flow-k |
| **Pydantic v2** | Schema validation ingest layeren |
| **Great Expectations** | Data quality gates |

## 🌐 Webapp + deployment

| Library | Indok |
|---------|-------|
| **Flask** | User kérte; egyszerű, jól ismert |
| **Jinja2** | Flask natív templating |
| **Plotly.js** | Interaktív TS chart-ok, hover, zoom |
| **HTMX** | Modern, JS-free interaktivitás (ne legyen React overkill) |
| **Tailwind CSS** | Gyors, modern UI utility-first |
| **Gunicorn + nginx** | Production serving |
| **Docker + docker-compose** | Container deploy |
| **GitHub Actions** | CI/CD |

---

## 📋 Architecture Decision Records

### ADR-001: Polars > Pandas
- **Kontextus**: 70k+ óra adat, sok feature transformation, multi-market.
- **Döntés**: Polars elsődleges. Pandas csak ott, ahol library kényszerít (mlforecast, neuralforecast).
- **Trade-off**: Steeper learning curve, kisebb ökoszisztéma, jegyzetfüzet példák ritkábbak.
- **Mitigáció**: Adapter határokon `df.to_pandas()` / `pl.from_pandas()`.

### ADR-002: Foundation modell — local-first
- **Döntés**: Chronos, TimesFM, Moirai **lokálisan** futnak (HuggingFace). TimeGPT csak **opcionális** (API).
- **Indok**: Reprodukálhatóság, költségmentesség, nincs internet-függőség, nincs vendor lock-in.
- **Trade-off**: Nagyobb modell méret lokálisan (GB-ok), lassabb CPU-n.

### ADR-003: Flask > FastAPI
- **Indok**: User kérte. Egyébként FastAPI lenne preferált (async + auto OpenAPI).
- **Mitigáció**: Flask 3.0 + `flask-pydantic` a request validációhoz.
- **Hatás**: Sync serving — foundation modellek inference-e blokkolhat, de portfolio scope-ban nem gond.

### ADR-004: No Kubernetes
- **Indok**: Portfolio projekt → overkill. Docker Compose + Render/Fly.io elég.
- **Mit veszítünk**: horizontal scaling, blue-green deploy. Nem releváns most.

### ADR-005: MLflow > Weights & Biases
- **Indok**: Self-hosted, ingyenes, OSS. W&B ingyen tier korlátozott team-re.
- **Trade-off**: W&B sweeps szebbek, de Optuna helyettesíti.

### ADR-006: DuckDB > Postgres
- **Indok**: Portfolio projekt — nincs concurrent write requirement. Analytics use-case-re DuckDB ideális (columnar, vectorized, parquet-native).
- **Trade-off**: Single-writer. Production-ben Postgres + TimescaleDB lenne.

### ADR-007: uv > poetry/pip-tools
- **Indok**: 2026-ra de facto standard, Rust-alapú, gyors.
- **Trade-off**: Fiatal tool, néha breaking change-ek.

---

## ✨ Stack-szintű előnyök

- **Egyetlen Python virtualenv** uv-val → reprodukálható.
- **Mind open-source és ingyenes** (kivéve opcionális TimeGPT credits).
- **Modern de stabil** — minden lib aktív 2026-ban.
- **CV-friendly**: minden ezen a stacken keresett szakmai skill (Polars, MLflow, Prefect, HuggingFace).

## ⚠️ Stack-szintű hátrányok / rizikók

| Rizikó | Hatás | Mitigáció |
|--------|-------|-----------|
| **Library verzió-konfliktus** (`neuralforecast` vs. `chronos` vs. `transformers`) | Magas | Pin verziók `uv.lock`-ban; ha kell, **külön environment per modell** (modular runner) |
| **Foundation TS lib instabil API** | Közepes | `tests/test_smoke.py` minden modellre + Docker image hash |
| **Polars learning curve** | Alacsony | Kezdetekben hibrid Pandas/Polars elfogadható |
| **MLflow tracking dir mérete** | Alacsony | Cleanup script + only-final-artifact policy |

---

## 🔄 Verzió-pinning stratégia

```toml
# pyproject.toml — example
[project]
dependencies = [
  "polars>=1.0,<2.0",
  "duckdb>=1.0,<2.0",
  "mlflow>=2.15,<3.0",
  "chronos-forecasting>=1.5,<2.0",
  # ...
]
```

- **Lower bound**: minimum funkcionalitás (újabb feature kell-e?).
- **Upper bound**: major verzió, ami breaking change-et hozhat.
- **`uv.lock` committed** — pontos verziók fixálva.

---

## ✅ Definition of Done

- [ ] `pyproject.toml` létrehozva, minden core dep felvéve.
- [ ] `uv sync` lefut hibátlanul Windows + Linux (CI) alatt.
- [ ] Smoke teszt: minden foundation modell `from X import Y` import zöld.
- [ ] ADR-ek commit-olva `docs/decisions/`-ben.

---

## 🔗 Következő lépés

→ [04_sprint0_setup.md](04_sprint0_setup.md) — kezdjük a fejlesztést.
