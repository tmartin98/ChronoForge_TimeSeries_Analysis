# 04 — Sprint 0: Setup (repo, CI, Docker skeleton)

> **Status**: not-started
> **Becsült munkamennyiség**: ~10 óra
> **Előfeltétel**: [03_tech_stack.md](03_tech_stack.md)

---

## 🎯 Cél

Működő dev környezet, repo, alap CI/CD, üres ChronoForge package, Docker skeleton — minden, ami kell, hogy Sprint 1-ben már csak kódot írj.

## 📋 Előfeltételek

- Python 3.11+ telepítve.
- `uv` telepítve (`pip install uv` vagy `winget install astral-sh.uv`).
- Git telepítve, GitHub account.
- Docker Desktop telepítve és fut.

---

## 🪜 Lépések

### 1. Repo init
```powershell
cd f:\MLProjects\ChronoForge
git init
uv init --package chronoforge --python 3.11
```

### 2. Core dependency-k
```powershell
uv add polars duckdb mlflow "hydra-core>=1.3" "pydantic>=2.6" httpx prefect
uv add --dev pytest ruff mypy pre-commit
```

### 3. `pyproject.toml` config
- Ruff: line-length 100, target Python 3.11.
- Mypy: strict mode src/-en.
- Pytest: `testpaths = ["tests"]`, coverage min 60%.

### 4. Pre-commit hooks
```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.5.0
    hooks: [{id: ruff, args: [--fix]}, {id: ruff-format}]
  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v1.10.0
    hooks: [{id: mypy, additional_dependencies: [pydantic, polars]}]
```
```powershell
pre-commit install
```

### 5. Mappastruktúra
```powershell
mkdir src\chronoforge\ingestion, src\chronoforge\storage, src\chronoforge\features
mkdir src\chronoforge\models, src\chronoforge\evaluation, src\chronoforge\postprocess
mkdir src\chronoforge\pipelines, src\chronoforge\webapp
mkdir config\data, config\model, config\experiment
mkdir notebooks, tests\unit, tests\integration, data\raw, data\curated, data\features
```
Adj minden Python mappához üres `__init__.py`-t.

### 6. GitHub Actions CI
`.github/workflows/ci.yml`:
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

### 7. Makefile
```makefile
install:
	uv sync
lint:
	uv run ruff check . && uv run mypy src/
test:
	uv run pytest -v
fmt:
	uv run ruff format .
```

### 8. Dockerfile (multi-stage skeleton)
```dockerfile
FROM python:3.11-slim AS base
WORKDIR /app
RUN pip install uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY src/ ./src/
CMD ["uv", "run", "python", "-m", "chronoforge.webapp.app"]
```

### 9. `docker-compose.yml`
```yaml
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.15
    ports: ["5000:5000"]
    command: mlflow server --host 0.0.0.0
    volumes: [./mlruns:/mlflow]
  webapp:
    build: .
    ports: ["8000:8000"]
    depends_on: [mlflow]
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
```

### 10. DVC init
```powershell
uv add --dev dvc
dvc init
# local remote (egyelőre)
dvc remote add -d storage ../chronoforge-dvc-storage
```

### 11. README skeleton
- Project tagline, hero placeholder, quickstart, badges.

### 12. Smoke teszt
`tests/unit/test_smoke.py`:
```python
def test_import():
    import chronoforge
    assert chronoforge is not None
```

---

## ✅ Definition of Done

- [ ] `uv sync` zöld.
- [ ] `make lint test` zöld.
- [ ] CI fut push-on, zöld.
- [ ] `docker compose up mlflow` → MLflow UI elérhető `localhost:5000`-en.
- [ ] Repo push-olva GitHub-ra (public).

---

## ✨ Előnyök

- Az alap-infrastruktúra **egyszer** beállítva → minden további sprint gyorsabb.
- CI early → minden későbbi PR validálódik.
- Pre-commit → consistent code style automatikus.

## ⚠️ Hátrányok / mire figyelj

- **Ne overengineering**: ne állíts be Kubernetes-t, monitoring stacket. Csak ami most kell.
- **uv új tool**: Windows-on néha cache-issue → ha gáz van, `uv cache clean`.
- **Pre-commit lassítja a commitot** elsőre (mypy install) — second time gyors.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| Mypy strict mode panaszkodik 3rd party-ra | `[[tool.mypy.overrides]] ignore_missing_imports = true` |
| Docker desktop Windows-on lassú build | Use BuildKit, multi-stage cache |
| uv lock-file CI-ben másmilyen platformra resolve-ol | `uv sync --frozen` |

---

## 🔗 Következő lépés

→ [05_sprint1_ingestion.md](05_sprint1_ingestion.md)
