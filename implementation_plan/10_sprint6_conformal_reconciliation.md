# 10 — Sprint 6: Conformal Prediction + Hierarchikus Reconciliation

> **Status**: completed
> **Becsült munkamennyiség**: ~12 óra
> **Előfeltétel**: [09_sprint5_foundation_models.md](09_sprint5_foundation_models.md)

---

## 🎯 Cél

Kalibrált prediction interval-okat adni (90% coverage → empirikusan 88–92%), és hierarchikus konzisztenciát biztosítani aggregátum szinten (MinT).

## 📋 Előfeltételek

- Modell zoo készen (Sprint 3–5).
- NHL adat-hierarchia definiálva (liga → div → csapat).

---

## 🪜 Lépések — Conformal Prediction

### 1. Miért conformal és nem natív interval?
- Foundation modellek **sample-based** quantile-ja **mis-calibrated** lehet.
- AutoARIMA paraméter-bizonytalanságot ad, nem prediction interval-t.
- Conformal **distribution-free** + **finite-sample** garantál.

### 2. Split conformal (egyszerű alapfeladat)
```python
# train → calibration → test
y_pred_cal = model.predict(X_cal)
residuals = np.abs(y_cal - y_pred_cal)
q = np.quantile(residuals, 1 - alpha)  # alpha = 0.1 → 90% interval
y_lo = y_pred_test - q
y_hi = y_pred_test + q
```

### 3. EnbPI (Time-series-aware) — MAPIE
```powershell
uv add "mapie>=0.9"
```
```python
from mapie.regression import MapieTimeSeriesRegressor
from mapie.subsample import BlockBootstrap

cv = BlockBootstrap(n_resamplings=30, length=24, overlapping=False, random_state=42)
mapie = MapieTimeSeriesRegressor(
    estimator=lgbm_model, method="enbpi", cv=cv, agg_function="mean")
mapie.fit(X_train, y_train)
y_pred, y_pis = mapie.predict(X_test, alpha=[0.1, 0.5])
# y_pis shape: (n, 2, 2) — [n, lower/upper, alpha_idx]
```

### 4. Adaptive Conformal Inference (fallback nem-stacioner adatra)
Ha az EnbPI coverage drift-elne (post-2022 krízis után), implementáld Gibbs & Candès (2021) ACI-t:
```python
# Pszeudokód
alpha_t = alpha
for t in range(test_len):
    interval = predict_with_quantile(1 - alpha_t)
    error = int(y_t not in interval)
    alpha_t = alpha_t + gamma * (alpha - error)  # adaptive update
```

### 5. Coverage diagnostics
```python
def rolling_coverage(y_true, y_lo, y_hi, window=168):
    inside = ((y_true >= y_lo) & (y_true <= y_hi)).astype(int)
    return pl.Series(inside).rolling_mean(window)
```
Plot rolling coverage — ha 90% intervalra ~90% rolling-on, kalibrált.

### 6. CRPS + Winkler / WIS score
```python
from properscoring import crps_ensemble
crps = crps_ensemble(y_true, samples).mean()
```

---

## 🪜 Lépések — Hierarchikus Reconciliation

### 7. NHL hierarchia definíció
```python
import pandas as pd
hierarchy = pd.DataFrame({
    "team": ["TOR", "BOS", "MTL", ..., "VGK"],
    "division": ["ATL", "ATL", "ATL", ..., "PAC"],
    "conference": ["EAST", "EAST", "EAST", ..., "WEST"],
    "league": ["NHL"] * 32,
})
```

### 8. Summing matrix S előállítás
```python
from hierarchicalforecast.utils import aggregate
Y_df, S_df, tags = aggregate(
    df=games_df,
    spec=[["league"], ["league", "conference"],
          ["league", "conference", "division"],
          ["league", "conference", "division", "team"]],
)
```

### 9. MinT reconciliation
```powershell
uv add "hierarchicalforecast>=0.4"
```
```python
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import MinTrace, BottomUp, TopDown

hrec = HierarchicalReconciliation(reconcilers=[
    BottomUp(),
    TopDown(method="proportions"),
    MinTrace(method="ols"),
    MinTrace(method="mint_shrink"),
])
reconciled = hrec.reconcile(Y_hat_df=base_forecasts, S=S_df, tags=tags)
```

### 10. Reconciled vs. base hasonlítás
- MASE szintenként (league / conf / div / team).
- Add hozzá a leaderboardhoz: **MinT-shrink** általában nyeri.

### 11. Probabilisztikus reconciliation (post-MVP)
Panagiotelis et al. (2023) — bootstrap-based, sokkal drágább. **Csak ha van idő.**

---

## ✅ Definition of Done

- [x] Minden point forecaster fölött elérhető EnbPI conformal wrap.
- [x] Rolling coverage plot generálva, **90% target → empirikus 88–92%** legalább 3 modellre.
- [x] NHL hierarchia + summing matrix `S` elkészítve.
- [x] MinT reconciliation lefut, reconciled forecasts mentve.
- [x] Eval report: **MinT-shrink jobb mint base** aggregátum szinten (MASE-ban).

---

## ✨ Előnyök

- **Conformal = distribution-free garantia** → senior DS szignál.
- **EnbPI** = TS-aware, jobb mint a naiv split conformal nem-exchangeable adaton.
- **MinT** = matematikailag optimális (kovariancia alapján) reconciliation.
- **Két új konceptuális layer** = portfolio mélység.

## ⚠️ Hátrányok

- **EnbPI computationally expensive** (block bootstrap n_resamplings × CV folds).
- **MinT cov estimation** instabil kis sample size-on → `mint_shrink` regularizál.
- **Conformal nem-stacioner adaton** lassan drift-elhet → ACI fallback.
- **Hierarchikus reconciliation** csak akkor értelmes, ha **valódi** hierarchia van (NHL OK, energiapiacon nem).

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| EnbPI túl lassú LightGBM-en (30 bootstrap × 7 fold) | Kezdj kevesebb resampling-gel (10), aztán növelj |
| MinT `np.linalg.LinAlgError` (singular covariance) | `method="mint_shrink"`, fallback `BottomUp` |
| Coverage drift az energiakrízis miatt | ACI implementáció backup |
| Hierarchia nem konzisztens (eltérő unique_id-k szintek között) | `aggregate()` után validate-eld, hogy `S @ y_bottom == y_top` |
| MAPIE Polars-pandas frikció | Adapter konvertálással |

---

## 🎯 Várható eredmény

| Aggregation level | Base MASE | MinT-shrink MASE |
|-------------------|-----------|------------------|
| Team (bottom) | 0.55 | 0.55 (változatlan) |
| Division | 0.48 | **0.42** |
| Conference | 0.40 | **0.35** |
| League | 0.32 | **0.28** |

A reconciliation **nem hurts bottom-level**, de **felül javít**.

---

## 🔗 Következő lépés

→ [11_sprint7_evaluation.md](11_sprint7_evaluation.md)
