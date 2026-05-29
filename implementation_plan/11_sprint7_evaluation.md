# 11 — Sprint 7: Evaluation Framework + Reproducible Report

> **Status**: completed
> **Becsült munkamennyiség**: ~10 óra
> **Előfeltétel**: [10_sprint6_conformal_reconciliation.md](10_sprint6_conformal_reconciliation.md)

---

## 🎯 Cél

Egyetlen `make report` parancs autogenerálja a teljes benchmark-riportot: leaderboard, Diebold-Mariano teszt, MCB plot, per-regime breakdown, PDF export.

## 📋 Előfeltételek

- Minden modell logolt MLflow-ba.
- Coverage + reconciliation metrikák megvannak.

---

## 🪜 Lépések

### 1. Metric library
`src/chronoforge/evaluation/metrics.py`:
```python
import numpy as np

def mase(y_true, y_pred, y_train, season=24):
    naive_err = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    return np.mean(np.abs(y_true - y_pred)) / naive_err

def smape(y_true, y_pred):
    return 200 * np.mean(np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true)))

def crps_ensemble(y_true, samples):  # samples: (n_obs, n_samples)
    from properscoring import crps_ensemble as _crps
    return _crps(y_true, samples).mean()

def wis(y_true, lower, upper, alpha):
    """Weighted Interval Score for a single (1-alpha) interval."""
    width = upper - lower
    penalty_lower = (2/alpha) * (lower - y_true) * (y_true < lower)
    penalty_upper = (2/alpha) * (y_true - upper) * (y_true > upper)
    return (width + penalty_lower + penalty_upper).mean()

def pinball_loss(y_true, y_pred, q):
    err = y_true - y_pred
    return np.mean(np.maximum(q*err, (q-1)*err))

def empirical_coverage(y_true, lower, upper):
    return ((y_true >= lower) & (y_true <= upper)).mean()
```

### 2. Diebold-Mariano teszt
`src/chronoforge/evaluation/diebold_mariano.py`:
```python
from scipy import stats
import numpy as np

def diebold_mariano(e1, e2, h=1, loss="mse"):
    """Two-sided DM test. e1, e2 = forecast errors of two models."""
    if loss == "mse": d = e1**2 - e2**2
    elif loss == "mae": d = np.abs(e1) - np.abs(e2)
    n = len(d)
    d_mean = d.mean()
    # Newey-West HAC variance
    gamma_0 = np.var(d, ddof=0)
    var = gamma_0
    for k in range(1, h):
        gamma_k = np.mean((d[k:] - d_mean) * (d[:-k] - d_mean))
        var += 2 * (1 - k/h) * gamma_k
    dm_stat = d_mean / np.sqrt(var / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_value
```

### 3. MCB diagram (Multiple Comparisons with the Best)
- Friedman test → rank per model per fold.
- Nemenyi post-hoc.
- Plot: avg rank ± critical difference.
- Library: `scikit-posthocs`.

### 4. Bootstrap CI a metrikákra
```python
def bootstrap_metric(metric_fn, y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = [metric_fn(y_true[idx], y_pred[idx])
              for idx in (rng.choice(n, n) for _ in range(n_boot))]
    return np.mean(scores), np.percentile(scores, [2.5, 97.5])
```

### 5. Per-horizon error breakdown
```python
errors_by_horizon = predictions_df.groupby("horizon_h")["abs_err"].agg(["mean", "median"])
```
Plot: error vs. horizon line plot per modell.

### 6. Per-regime breakdown
- Peak (18–22h) vs. off-peak (02–05h).
- Winter (DJF) vs. summer (JJA).
- Crisis (2022) vs. normal.

### 7. Reporter — összegyűjti MLflow runokat
`src/chronoforge/evaluation/reporter.py`:
```python
import mlflow
def collect_runs(experiment_name):
    exp = mlflow.get_experiment_by_name(experiment_name)
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    return runs.sort_values("metrics.mase")
```

### 8. Markdown report Jinja2 template
`src/chronoforge/evaluation/templates/report.md.j2`:
```markdown
# ChronoForge Benchmark Report — {{date}}

## Dataset: {{dataset}}
- Period: {{period_start}} → {{period_end}}
- Horizon: {{horizon}} hours, {{n_origins}} walk-forward origins

## Leaderboard
| Rank | Model | MASE | sMAPE | RMSE | CRPS | Cov90 | p95 lat |
|------|-------|------|-------|------|------|-------|---------|
{% for r in leaderboard %}| {{loop.index}} | {{r.model}} | {{r.mase}} | ... |
{% endfor %}

## Diebold-Mariano matrix
![DM heatmap](figures/dm_matrix.png)

## Per-regime breakdown
{{regime_table}}

## Recommendation
> {{recommendation_text}}
```

### 9. PDF export (WeasyPrint)
```powershell
uv add weasyprint
```
```python
from weasyprint import HTML
HTML(string=markdown_to_html(report_md)).write_pdf("reports/benchmark.pdf")
```

### 10. Makefile target
```makefile
report:
	uv run python -m chronoforge.evaluation.reporter \
		--experiment chronoforge_full \
		--output reports/benchmark_$(shell date +%Y-%m-%d).md
```

---

## ✅ Definition of Done

- [ ] `make report` autogenerálja a markdown + PNG figures + PDF-et.
- [ ] Leaderboard tartalmaz: MASE, sMAPE, RMSE, CRPS, WIS, Coverage90, p50/p95 latency.
- [ ] DM teszt heatmap minden modellpárra (csak post-2024 holdout-on).
- [ ] MCB plot generálva.
- [ ] Per-regime breakdown (peak/off-peak, winter/summer, crisis/normal).
- [ ] Recommendation text generálva data-driven módon (legjobb price/performance modell).

---

## ✨ Előnyök

- **Reprodukálható**: 1 parancs → teljes report.
- **Statisztikailag védhető**: nem subjective "X jobb mint Y", hanem DM p-value.
- **Recruiter-friendly**: PDF megosztható, professional look.
- **CI integráció**: heti automated re-run (Sprint 9-ben).

## ⚠️ Hátrányok

- **DM teszt** assumption-érzékeny (Newey-West lag választás).
- **Bootstrap CI** lassú nagy n-en (1000 resample × hosszú series).
- **Jinja2 markdown templating** néha escape-issue (latex-ben rosszabb lenne, ne menj oda).

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| DM teszt feltételezés-sértés (autokorrelált errors h>1-nél) | Newey-West HAC variance, csak `h=horizon` lag |
| MCB plot Friedman p-value > 0.05 | Bemutat ezt is — nem minden modell szignifikánsan különbözik |
| MLflow run hiányos metric (nem futott végig) | Filter `run.status == "FINISHED"` |
| WeasyPrint Windows install nehézkes | Docker-ben generáld a PDF-et |
| Leaderboard "best of best" overfitting (multiple comparison) | MCB plot + Bonferroni correction említése |

---

## 🎯 Példa report kimenet (sanity check)

```markdown
## Leaderboard (HU 24h, post-2024 holdout, 90 origins)
| Rank | Model | MASE | CRPS | Cov90 | p95 lat |
|------|-------|------|------|-------|---------|
| 1 | Moirai-Large (+exog) | 0.38 | 5.4 | 91.2% | 1100ms |
| 2 | LightGBM tuned | 0.42 | 6.1 | 89.8% | 12ms ⚡ |
| 3 | Chronos-T5-Large | 0.44 | 5.9 | 90.3% | 1200ms |
| 4 | TFT | 0.45 | 6.3 | 91.5% | 320ms |
| 5 | TimesFM-2.0 | 0.48 | 6.8 | 88.1% | 850ms |
| ... | | | | | |
| 11 | SeasonalNaive_24 | 0.78 | 11.2 | 85.4% | 1ms |

## Recommendation
> **LightGBM tuned** = best price/performance (90× faster than Moirai, 10% MASE penalty).
> Use **Moirai-Large** for cold-start or regime-shift periods if latency budget > 1s.
```

---

## 🔗 Következő lépés

→ [12_sprint8_webapp.md](12_sprint8_webapp.md)
