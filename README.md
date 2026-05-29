# ChronoForge

> **End-to-end time series forecasting benchmark** — foundation models vs classical ML, head-to-head.

[![CI](https://github.com/YOUR_GITHUB/ChronoForge/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_GITHUB/ChronoForge/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What is ChronoForge?

ChronoForge is a **portfolio-grade ML platform** that benchmarks 12+ forecasting models across two real-world domains, comparing foundation models against classical approaches with statistically rigorous evaluation.

| Family | Models |
|--------|--------|
| **Foundation** | Chronos (Amazon), TimesFM (Google), Moirai (Salesforce), TimeGPT (Nixtla) |
| **Deep learning** | N-BEATS, NHITS, TFT, PatchTST (via neuralforecast) |
| **Classical ML** | LightGBM + lag features (via mlforecast) |
| **Statistical** | AutoARIMA, ETS, Theta (via statsforecast) |

**Key differentiators:**
- Diebold-Mariano test + MCB plot for statistical significance
- EnbPI conformal prediction intervals
- MinT hierarchical reconciliation
- Live interactive Flask dashboard (two domains: energy + NHL)

---

## Live Dashboard

The webapp serves two domains at runtime:

| URL | Description |
|-----|-------------|
| `/` | Landing page — domain selector |
| `/energy` | Hungarian electricity price dashboard |
| `/energy/forecast` | Interactive model comparison with HTMX live chart |
| `/energy/compare` | Side-by-side model outputs |
| `/energy/leaderboard` | Metric leaderboard, sortable by model |
| `/nhl` | NHL standings with win% progress bars, G+/G−, GPG |
| `/nhl/games` | Full game log with scores and shots |
| `/nhl/forecast` | Per-team per-stat forecast with stats summary card |

**Tech:** Flask 3 · Jinja2 · HTMX · Plotly.js · Tailwind CSS CDN

---

## Quickstart

```bash
# Prerequisites: Python 3.11+, uv

git clone https://github.com/YOUR_GITHUB/ChronoForge.git
cd ChronoForge

# Install all dependencies (creates .venv automatically)
make install

# Run unit tests
make test

# Start Flask webapp (dev mode)
python -c "from chronoforge.webapp.app import create_app; create_app().run(debug=True, port=5050)"
# → http://localhost:5050

# Start MLflow UI (requires Docker)
make mlflow   # → http://localhost:5000

# Lint + type-check
make lint
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DUCKDB_PATH` | `data/curated/chronoforge.duckdb` | DuckDB database path |
| `ENTSOE_API_KEY` | — | ENTSO-E Transparency Platform API key |
| `TIMEGPT_TOKEN` | — | Nixtla TimeGPT API token |
| `SECRET_KEY` | `dev-secret-do-not-use-in-prod` | Flask session secret |

Copy `.env.example` to `.env` and fill in secrets before running pipelines.

---

## Project structure

```
ChronoForge/
├── src/chronoforge/
│   ├── ingestion/        # ENTSO-E, Open-Meteo, NHL API clients
│   ├── storage/          # DuckDB schema + read/write helpers
│   ├── features/         # Calendar, lag, rolling, weather joins
│   ├── models/           # Adapters for all 12+ models (unified API)
│   ├── evaluation/       # Metrics, DM test, MCB, conformal, splitter
│   ├── postprocess/      # Conformal intervals, MinT reconciliation
│   ├── pipelines/        # Prefect flows (ingest, backfill, train)
│   └── webapp/           # Flask app factory, blueprints, charts
│       ├── routes/
│       │   ├── views.py      # Energy domain blueprint
│       │   ├── nhl_views.py  # NHL domain blueprint
│       │   └── api.py        # JSON API endpoints
│       ├── chart.py          # Plotly figure builders
│       ├── app.py            # create_app() factory
│       └── templates/        # Jinja2 templates (base, energy, nhl)
├── config/               # Hydra YAML configs (data, model, experiment)
├── tests/
│   └── unit/             # 316 tests, ~80% webapp coverage
├── data/                 # raw / curated / features (DVC tracked)
├── docs/decisions/       # ADR documents
├── .github/workflows/    # CI (lint + test on Python 3.11 & 3.12)
├── Dockerfile
├── docker-compose.yml    # MLflow + webapp services
├── Makefile
└── pyproject.toml
```

---

## Architecture

```
  ENTSO-E API ──┐
  Open-Meteo ───┼──▶  Ingestion  ──▶  DuckDB  ──▶  Feature Eng  ──▶  Models (12+)
  NHL API ───────┘                                                          │
                                                                       MLflow
                                                                       Evaluation
                                                                       (DM, MCB,
                                                                        conformal)
                                                                            │
                                                                      Flask Webapp
                                                                     (energy + NHL)
```

---

## Datasets

| Domain | Source | Period | Frequency | Target |
|--------|--------|--------|-----------|--------|
| **HU electricity** | ENTSO-E / Open-Meteo | 2018–2025 | 1h | Day-ahead price (EUR/MWh) |
| **NHL** | NHL API / MoneyPuck | 2024–2025 | per game | Goals / shots per game |

> **Note:** ENTSO-E data requires an API key. NHL game data (699 games, 32 teams) is pre-loaded in the DuckDB database.

---

## Tech stack

| Layer | Libraries |
|-------|-----------|
| **Data** | Polars ≥1.0, DuckDB ≥1.0, DVC |
| **ML** | statsforecast, mlforecast, neuralforecast, LightGBM |
| **Foundation models** | Chronos, TimesFM, Moirai, TimeGPT |
| **Evaluation** | MAPIE (conformal), hierarchicalforecast (MinT), sktime (CV) |
| **MLOps** | MLflow, Hydra, Prefect, Optuna |
| **Webapp** | Flask 3, Jinja2, HTMX 1.9, Plotly.js 5, Tailwind CSS |
| **Infra** | Docker, GitHub Actions CI |

---

## Sprint progress

| Sprint | Goal | Status |
|--------|------|--------|
| 0 | Repo, CI, Docker, DuckDB schema, base model API | ✅ Done |
| 1 | Data ingestion — ENTSO-E, Open-Meteo, NHL | ✅ Done |
| 2 | Feature engineering + EDA | ✅ Done |
| 3 | Statistical & ML baselines | ✅ Done |
| 4 | Deep learning (N-BEATS, TFT, PatchTST) | ✅ Done |
| 5 | Foundation model adapters | ✅ Done |
| 6 | Conformal intervals + MinT reconciliation | ✅ Done |
| 7 | Evaluation report (DM test, MCB plot) | ✅ Done |
| 8 | Flask dashboard — energy + NHL domains | ✅ Done |
| 9 | Deploy + benchmark report | ⏳ Planned |

---

## Running tests

```bash
# Unit tests only (fast, no GPU needed)
make test

# Full suite including DL models (requires GPU recommended)
make test-all
```

Current status: **316 passed, 7 skipped** (DL model skips on CPU-only CI).

---

## License

MIT — see [LICENSE](LICENSE).
