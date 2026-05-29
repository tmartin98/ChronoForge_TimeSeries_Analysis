# ── Stage 1: base + deps ──────────────────────────────────────────────────────
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv==0.4.0

# Copy dependency spec and lock file first (cache-friendly)
COPY pyproject.toml uv.lock ./

# Install production deps only (no [foundation] extras — too heavy for webapp)
RUN uv sync --frozen --no-dev --no-install-project

# ── Stage 2: app ──────────────────────────────────────────────────────────────
FROM base AS app

# Copy source
COPY src/ ./src/

# Install the package itself
RUN uv sync --frozen --no-dev

# ── Stage 3: dev (for local testing with all dev deps) ───────────────────────
FROM app AS dev

RUN uv sync --frozen

# ── Final image ───────────────────────────────────────────────────────────────
FROM app AS final

EXPOSE 8000

# gunicorn serves the Flask app
CMD ["uv", "run", "gunicorn", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--timeout", "120", \
     "chronoforge.webapp.app:create_app()"]
