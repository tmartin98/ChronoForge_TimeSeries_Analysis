# 12 — Sprint 8: Flask + Jinja2 webapp

> **Status**: completed
> **Becsült munkamennyiség**: ~15 óra
> **Előfeltétel**: [11_sprint7_evaluation.md](11_sprint7_evaluation.md)

---

## 🎯 Cél

Interaktív dashboard, ahol a recruiter **élőben** ki tudja próbálni a forecasterst, és összehasonlítást kap modellek között.

## 📋 Előfeltételek

- Legalább 3-4 modell deploy-olható (MLflow Registry-ben "Production" tag).
- Forecasts tábla DuckDB-ben friss adattal.

---

## 🪜 Lépések

### 1. Flask app factory
`src/chronoforge/webapp/app.py`:
```python
from flask import Flask

def create_app(config=None):
    app = Flask(__name__)
    app.config.from_object(config or "chronoforge.webapp.config.Default")

    from .routes.views import bp as views_bp
    from .routes.api import bp as api_bp
    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=8000, debug=False)
```

### 2. Routes — view layer
`src/chronoforge/webapp/routes/views.py`:
```python
from flask import Blueprint, render_template
from chronoforge.storage import duckdb_io
bp = Blueprint("views", __name__)

@bp.route("/")
def dashboard():
    latest = duckdb_io.latest_forecast(market="HU")
    leaderboard = duckdb_io.leaderboard(window_days=7)
    chart_json = build_forecast_chart(latest)
    return render_template("dashboard.html",
        leaderboard=leaderboard, chart_json=chart_json)

@bp.route("/forecast")
def forecast_form():
    return render_template("forecast.html",
        models=duckdb_io.list_models(),
        markets=["HU", "DE", "AT"])

@bp.route("/compare")
def compare(): ...

@bp.route("/leaderboard")
def leaderboard(): ...
```

### 3. Routes — API layer
`src/chronoforge/webapp/routes/api.py`:
```python
from flask import Blueprint, request, jsonify
from chronoforge.models import get_forecaster
bp = Blueprint("api", __name__)

@bp.route("/forecast", methods=["POST"])
def api_forecast():
    body = request.get_json()
    model = get_forecaster(body["model"])  # cached load from MLflow Registry
    history = duckdb_io.fetch_history(body["market"], body["lookback_hours"])
    model.fit(history)
    result = model.predict(horizon=body["horizon"])
    return jsonify({
        "model": body["model"],
        "predictions": result.point.to_dicts(),
        "quantiles": result.quantiles.to_dicts() if result.quantiles is not None else None,
    })

@bp.route("/healthz")
def healthz():
    return {"status": "ok"}, 200
```

### 4. Plotly chart builder
```python
import plotly.graph_objects as go
import plotly.io as pio

def build_forecast_chart(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["ts"], y=df["actual"], name="Actual",
                              line=dict(color="black")))
    fig.add_trace(go.Scatter(x=df["ts"], y=df["y_hat"], name="Forecast",
                              line=dict(color="royalblue")))
    fig.add_trace(go.Scatter(
        x=list(df["ts"]) + list(df["ts"])[::-1],
        y=list(df["upper_90"]) + list(df["lower_90"])[::-1],
        fill="toself", fillcolor="rgba(65,105,225,0.15)",
        line=dict(width=0), name="90% CI"))
    fig.update_layout(template="plotly_white", height=400, margin=dict(t=20))
    return pio.to_json(fig)
```

### 5. Base template
`templates/base.html`:
```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{% block title %}ChronoForge{% endblock %}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.0.min.js"></script>
  <script src="https://unpkg.com/htmx.org@1.9.12"></script>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-50 text-slate-900">
  <nav class="bg-slate-900 text-white px-6 py-3 flex gap-6">
    <a href="/" class="font-bold">⚒ ChronoForge</a>
    <a href="/forecast">Forecast</a>
    <a href="/compare">Compare</a>
    <a href="/leaderboard">Leaderboard</a>
  </nav>
  <main class="max-w-6xl mx-auto p-6">{% block content %}{% endblock %}</main>
</body>
</html>
```

### 6. Dashboard view template
```html
{% extends "base.html" %}
{% block content %}
<h1 class="text-2xl font-bold mb-4">Latest forecast: HU Day-Ahead Price</h1>
<div id="chart" class="bg-white rounded-lg shadow p-4"></div>
<script>
  Plotly.newPlot('chart', {{ chart_json | safe }}.data, {{ chart_json | safe }}.layout);
</script>

<h2 class="text-xl mt-8 mb-2">Top models (last 7 days)</h2>
<table class="min-w-full bg-white rounded-lg shadow">
  <thead><tr><th>Model</th><th>MASE</th><th>Cov 90%</th><th>p95 lat</th></tr></thead>
  <tbody>
    {% for row in leaderboard %}
    <tr><td>{{row.model}}</td><td>{{"%.3f"|format(row.mase)}}</td>
        <td>{{"%.1f%%"|format(row.cov90*100)}}</td><td>{{row.p95_ms}}ms</td></tr>
    {% endfor %}
  </tbody>
</table>
{% endblock %}
```

### 7. HTMX interactivity — model dropdown
```html
<select name="model"
        hx-get="/forecast/chart"
        hx-target="#chart-container"
        hx-trigger="change"
        class="border rounded p-2">
  {% for m in models %}<option value="{{m}}">{{m}}</option>{% endfor %}
</select>
<div id="chart-container">{% include "_chart.html" %}</div>
```

### 8. Compare page
- 2-3 modell egyszerre kiválasztható (multi-select).
- Plotly overlay → könnyű vizuális összehasonlítás.

### 9. Leaderboard page
- HTMX sortable table.
- Filter: dataset, dátumtartomány.

### 10. Caching réteg
```python
from functools import lru_cache
@lru_cache(maxsize=8)
def get_forecaster_cached(model_name): return get_forecaster(model_name)
```
⚠️ Foundation modellek **lassú load** — fontos a caching!

### 11. Production server
```powershell
uv add gunicorn
uv run gunicorn -w 2 -b 0.0.0.0:8000 "chronoforge.webapp.app:create_app()"
```

### 12. Tesztek
```python
def test_dashboard_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"ChronoForge" in response.data
```

---

## ✅ Definition of Done

- [ ] `localhost:8000` → dashboard betölt, chart látszik.
- [ ] `/forecast` model váltás HTMX-szel működik reload nélkül.
- [ ] `/compare` 2 modell overlay.
- [ ] `/leaderboard` sortable HTMX-szel.
- [ ] `/healthz` 200.
- [ ] `/api/forecast` JSON response (curl/Postman teszt).
- [ ] Lighthouse score > 90 (performance + accessibility).
- [ ] Mobile-responsive (Tailwind helps).

---

## ✨ Előnyök

- **HTMX > React**: kevesebb JS, ugyanaz az UX → kisebb projektmaintenance.
- **Plotly.js**: zero-cost interactive charts (hover, zoom, save PNG).
- **Tailwind CDN**: nincs build step, gyors prototype.
- **Recruiter-friendly**: live demo URL > GitHub README.

## ⚠️ Hátrányok

- **Flask sync** — foundation modell inference blokkol egy worker-t.
- **Gunicorn 2 worker** + nagy foundation modell → 6GB RAM könnyen.
- **Plotly.js bundle** ~3MB — első load lassabb.
- **HTMX learning curve** ha nem ismered.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| Foundation modell minden request-re újra betöltődik | Module-level singleton + `lru_cache` |
| Cold start free tier-en (Render/Fly) lassú | `/healthz` ping background workerrel + warm-up |
| Plotly JSON nagy (10MB+ heti adat) | Downsample server-side, csak utolsó 7 nap default |
| CSRF, ha POST formok lesznek | `flask-wtf` |
| XSS — user input render | Jinja2 `| safe` filter csak controlled JSON-ra |
| RAM OOM Render free 512MB-en | Csak kis Chronos modell webappban, nagyok offline |

---

## 🔗 Következő lépés

→ [13_sprint9_deployment.md](13_sprint9_deployment.md)
