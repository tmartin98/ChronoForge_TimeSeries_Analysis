.PHONY: install lint fmt test test-all clean docker-up docker-down mlflow report help

# ── Default ──────────────────────────────────────────────────────────────────
.DEFAULT_GOAL := help

help:
	@echo ""
	@echo "ChronoForge — available make targets:"
	@echo "  install      Install all dependencies (uv sync)"
	@echo "  lint         Run ruff + mypy"
	@echo "  fmt          Auto-format with ruff"
	@echo "  test         Run unit tests with coverage"
	@echo "  test-all     Run all tests (unit + integration)"
	@echo "  clean        Remove __pycache__, .pytest_cache, .mypy_cache, dist/"
	@echo "  docker-up    docker compose up -d (MLflow + webapp)"
	@echo "  docker-down  docker compose down"
	@echo "  report       Generate benchmark report (Markdown + figures)"
	@echo "  mlflow       Start MLflow UI only (localhost:5000)"
	@echo ""

# ── Dev setup ─────────────────────────────────────────────────────────────────
install:
	uv sync --dev
	pre-commit install

# ── Lint + type-check ─────────────────────────────────────────────────────────
lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src/

fmt:
	uv run ruff format .
	uv run ruff check --fix .

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	uv run pytest tests/unit -v

test-all:
	uv run pytest -v

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "dist" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name ".coverage" -delete 2>/dev/null || true

# ── Docker ────────────────────────────────────────────────────────────────────
docker-up:
	docker compose up -d

docker-down:
	docker compose down

mlflow:
	docker compose up -d mlflow
	@echo "MLflow UI → http://localhost:5000"

# ── Report ────────────────────────────────────────────────────────────────────
REPORT_DATE := $(shell date +%Y-%m-%d)
REPORT_EXPERIMENT ?= chronoforge_full

report:
	@mkdir -p reports/figures
	uv run python -m chronoforge.evaluation.reporter \
		--experiment $(REPORT_EXPERIMENT) \
		--output reports/benchmark_$(REPORT_DATE).md \
		--figures-dir reports/figures
	@echo "Report → reports/benchmark_$(REPORT_DATE).md"
