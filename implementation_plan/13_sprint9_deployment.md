# 13 — Sprint 9: Deployment, Demo, Polírozás

> **Status**: not-started
> **Becsült munkamennyiség**: ~10 óra
> **Előfeltétel**: [12_sprint8_webapp.md](12_sprint8_webapp.md)

---

## 🎯 Cél

Public URL-en élesíteni az appot, demo videót készíteni, README-t portfolio-grade-re polírozni, opcionálisan blog post-ot írni.

---

## 🪜 Lépések

### 1. Multi-stage Dockerfile optimalizálás
```dockerfile
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.11-slim AS runtime
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src/ ./src/
COPY data/curated/ ./data/curated/
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "chronoforge.webapp.app:create_app()"]
```

### 2. `docker-compose.yml` production
```yaml
services:
  webapp:
    build: .
    ports: ["8000:8000"]
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      DUCKDB_PATH: /data/chronoforge.duckdb
    volumes: [./data:/data]
    restart: unless-stopped
    deploy:
      resources:
        limits: {memory: 2G}
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.15
    ports: ["5000:5000"]
    volumes: [./mlruns:/mlflow]
    command: mlflow server --host 0.0.0.0
    restart: unless-stopped
```

### 3. Deploy target választás

| Platform | Pro | Kontra | Verdict |
|----------|-----|--------|---------|
| **Fly.io** | Generous free tier, Docker natív | Cold start 5–10s | ⭐ Ajánlott |
| **Render** | Egyszerű, free 512MB | RAM kevés foundation modellhez | OK kis modellnek |
| **Railway** | Szép UI, $5 trial | Nem ingyenes | OK ha van credit |
| **Hetzner VPS** | Always-on, $4/mo | Kézi setup | Túl ki kis projekthez |

**MVP**: Fly.io free tier (~256MB RAM, csak Chronos-Tiny + LightGBM).
**Polished**: Hetzner CX11 €4/mo + Caddy reverse proxy.

### 4. Fly.io deploy
```powershell
flyctl launch
flyctl deploy
flyctl scale memory 1024
```

### 5. Custom domain (opcionális)
- `chronoforge.dev` registráció ($1–10/mo).
- Cloudflare DNS + SSL.

### 6. Monitoring + alerting
- Fly.io built-in metrics dashboard.
- Bonus: UptimeRobot ingyenes ping monitor.

### 7. Demo videó (5–8 perc)
Script outline:
1. **0:00–0:30** — Intro: probléma (forecasting, foundation models hype).
2. **0:30–2:00** — Architecture walk-through.
3. **2:00–4:00** — Live dashboard demo, model váltás.
4. **4:00–5:30** — Eval report deep dive (DM teszt, MCB plot).
5. **5:30–6:30** — Code highlight: BaseForecaster adapter pattern.
6. **6:30–7:30** — Findings + conclusion: "LightGBM hard to beat".
7. **7:30–8:00** — Outro + GitHub link.

Eszköz: **OBS Studio** (ingyenes) + **DaVinci Resolve** (ingyenes vágás).

### 8. README polírozás

Sablon:
```markdown
# ⚒ ChronoForge

> End-to-end benchmark comparing 2024–2026 time-series foundation models
> (Chronos, TimesFM, Moirai) against classical baselines (LightGBM, TFT).

![demo gif](docs/demo.gif)

[![CI](badge)](url) [![Live Demo](badge)](https://chronoforge.fly.dev)

## 🎯 TL;DR
Across 90 walk-forward origins on HU energy day-ahead prices (post-2024 holdout):
- 🥇 **Moirai-Large** (foundation, +exog): MASE **0.38**
- 🥈 **LightGBM tuned**: MASE **0.42**, **90× faster** → best price/performance
- 🥉 Chronos-T5-Large: MASE 0.44

## 🏗 Architecture
[mermaid diagram]

## 🚀 Quickstart
docker compose up
open http://localhost:8000

## 📊 Results
[leaderboard table + 1 chart]

## 🧰 Tech stack
[badges row]

## 📂 Deep dives
- [Implementation plan](implementation_plan/)
- [Results analysis](docs/results.md)
- [Architecture deep dive](docs/architecture.md)
```

### 9. Architecture diagram
Mermaid (rendereli GitHub) vagy Excalidraw export:
```mermaid
graph LR
    A[ENTSO-E API] --> B[Ingestion]
    B --> C[DuckDB]
    C --> D[Feature Engine]
    D --> E[Model Zoo]
    E --> F[MAPIE Conformal]
    F --> G[MLflow]
    G --> H[Flask Webapp]
```

### 10. Blog post (opcionális, **óriási boost!**)
Címek:
- *"Do TS Foundation Models actually beat LightGBM? I benchmarked 12 of them"*
- *"3 months of building ChronoForge: lessons from a multi-model forecasting platform"*

Platform: Medium / dev.to / personal blog.

### 11. LinkedIn post
Tartalom: hero image + tl;dr + GitHub link + demo URL.
Tag: #DataScience #MLOps #TimeSeries #ForecastingFoundationModels.

---

## ✅ Definition of Done

- [ ] Public URL elérhető (legalább 1 platform).
- [ ] README hero GIF, badges, live demo link, quickstart.
- [ ] Architecture diagram (PNG vagy mermaid).
- [ ] Demo videó publikálva (YouTube unlisted).
- [ ] Repo public, csillag számláló elindítva. 🌟
- [ ] LinkedIn post (opcionális).
- [ ] Blog post draft (opcionális).
- [ ] CV-be felvéve a project (3 bullet).

---

## ✨ Előnyök

- **Public URL** > GitHub README — recruiter 30 mp alatt ítél.
- **Demo videó** > screenshots — látja, hogy működik.
- **Blog post** = ön-marketing + SEO + community feedback.

## ⚠️ Hátrányok

- **Free tier cold start** = első user-t bosszantja.
- **Custom domain** = $1/mo, de portfolio-szinten megéri.
- **Demo videó** = 4–8 óra production time.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| Free tier OOM (foundation modell betölt) | Csak kis modell live-on, nagyok csak offline run |
| Cold start UX bad | Health check ping cron / „Loading..." spinner |
| Demo video reveals bug | Stage adat snapshot, multiple takes |
| GitHub README hosszú, nem olvassák | TL;DR pillanatos legyen, GIF kötelező |
| Live URL down interjú napján | Lokál Docker compose backup screen-share |
| Adat scraping legal grey area (NHL, MoneyPuck) | Csak personal-use, attribute source, ne hostolj raw data-t |

---

## 🔗 Következő lépés (post-MVP)

→ [16_portfolio_packaging.md](16_portfolio_packaging.md) — CV bullets, interjú prep.
→ Visszacsatolás a teljes [`../IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) **18. szekciójához** a továbbfejlesztési ötletekért (LoRA fine-tune, online learning, causal feature attribution).
