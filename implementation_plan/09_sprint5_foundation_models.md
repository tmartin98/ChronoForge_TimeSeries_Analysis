# 09 — Sprint 5: Foundation modellek (Chronos, TimesFM, Moirai, TimeGPT)

> **Status**: not-started
> **Becsült munkamennyiség**: ~18 óra
> **Előfeltétel**: [08_sprint4_deep_learning.md](08_sprint4_deep_learning.md)

---

## 🎯 Cél

A projekt **központi attrakciója**: a 2024–2026 foundation TS modellek (Chronos, TimesFM, Moirai, TimeGPT) zero-shot integrálása, latency benchmark, sample-based quantile-ok.

## 📋 Előfeltételek

- Sprint 3+4 modellek futnak → van mihez hasonlítani.
- HuggingFace account (Moirai/TimesFM gated lehet).
- (Opcionális) Nixtla TimeGPT API key.

---

## 🪜 Lépések

### 1. Chronos integráció
```powershell
uv add "chronos-forecasting>=1.5"
```
`src/chronoforge/models/chronos_adapter.py`:
```python
import torch, numpy as np
from chronos import ChronosPipeline

class ChronosForecaster(BaseForecaster):
    def __init__(self, model_id="amazon/chronos-t5-large", context_len=512):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.pipeline = ChronosPipeline.from_pretrained(
            model_id, device_map=device, torch_dtype=dtype)
        self.context_len = context_len
        self.history = None

    def fit(self, train: pl.DataFrame) -> None:
        # Zero-shot: no actual fitting, just store context
        self.history = train["y"].to_numpy()[-self.context_len:]

    def predict(self, horizon: int, exog_future=None) -> ForecastResult:
        ctx = torch.tensor(self.history, dtype=torch.float32)
        forecast = self.pipeline.predict(
            context=ctx, prediction_length=horizon, num_samples=100)
        samples = forecast[0].numpy()  # (num_samples, horizon)
        quantiles = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
        return ForecastResult(
            point=pl.DataFrame({"y_hat": quantiles[1]}),
            quantiles=pl.DataFrame({"q_05": quantiles[0], "q_50": quantiles[1], "q_95": quantiles[2]}),
            model_name="chronos-t5-large", elapsed_sec=..., metadata={})

    supports_exogenous = False  # univariate
    supports_quantiles = True   # sample-based
```

### 2. Chronos modell-méret döntés
| Modell | Params | RAM | CPU latency | GPU latency |
|--------|--------|-----|-------------|-------------|
| `chronos-t5-tiny` | 8M | ~50MB | ~50ms | ~10ms |
| `chronos-t5-small` | 46M | ~200MB | ~200ms | ~30ms |
| `chronos-t5-base` | 200M | ~800MB | ~500ms | ~80ms |
| `chronos-t5-large` | 710M | ~3GB | ~1500ms | ~200ms |

**MVP**: `small` (gyors iteráció). **Final benchmark**: `large`.

### 3. TimesFM integráció
```powershell
uv add timesfm
```
```python
import timesfm
model = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(
        backend="gpu" if torch.cuda.is_available() else "cpu",
        per_core_batch_size=32,
        horizon_len=24,
        context_len=512,  # max 2048
    ),
    checkpoint=timesfm.TimesFmCheckpoint(
        huggingface_repo_id="google/timesfm-2.0-500m-pytorch"))
forecast, quantile_forecast = model.forecast(
    inputs=[history_array], freq=[0])  # 0 = hourly
```

### 4. Moirai integráció
```powershell
uv add uni2ts
```
```python
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
module = MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-large")
model = MoiraiForecast(
    module=module, prediction_length=24, context_length=512,
    patch_size="auto", num_samples=100,
    target_dim=1,
    feat_dynamic_real_dim=3,  # weather features!
    past_feat_dynamic_real_dim=0)
predictor = model.create_predictor(batch_size=32)
forecasts = list(predictor.predict(test_data.input))
```

⚠️ Moirai a GluonTS data format-ot várja → adapter szükséges.

### 5. TimeGPT (opcionális)
```python
import os
from nixtla import NixtlaClient

if api_key := os.getenv("NIXTLA_API_KEY"):
    nixtla = NixtlaClient(api_key=api_key)
    fcst = nixtla.forecast(df=df_pd, h=24, level=[80, 90], freq="h",
                            target_col="y", time_col="ds", id_col="unique_id")
else:
    print("Skipping TimeGPT — no API key")
```

⚠️ **Cap a request count**: ne küldj 1000 walk-forward fold-ot a free tier-en.

### 6. Latency benchmark
`src/chronoforge/evaluation/latency.py`:
```python
import time
def benchmark_inference(model: BaseForecaster, history, horizon=24, n_runs=100):
    # warmup
    for _ in range(5): model.predict(horizon)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(horizon)
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50": np.percentile(times, 50),
            "p95": np.percentile(times, 95),
            "p99": np.percentile(times, 99)}
```
Logold MLflow-ba minden modellre.

### 7. Batch inference optimalizálás
- Chronos: `batch_size=64` ha GPU + bf16.
- Moirai: `predictor(batch_size=32)`.
- TimesFM: `per_core_batch_size=32`.

### 8. ONNX export (opcionális, post-MVP)
```python
torch.onnx.export(pipeline.model, dummy_input, "chronos.onnx", opset_version=17)
```
→ inference speedup 1.5–3×.

### 9. Smoke tesztek
```python
def test_chronos_small_cpu_smoke():
    f = ChronosForecaster("amazon/chronos-t5-tiny")
    f.fit(pl.DataFrame({"y": np.arange(512.0)}))
    result = f.predict(horizon=24)
    assert result.point.shape == (24, 1)
    assert result.quantiles is not None
```

---

## ✅ Definition of Done

- [ ] Mind a 4 foundation modell (legalább Chronos + TimesFM + Moirai) lefutott zero-shot.
- [ ] MLflow runs láthatóak, MASE + CRPS metrikák logolva.
- [ ] Latency table elkészítve mind a 4-re (p50/p95/p99).
- [ ] Smoke teszt minden adapterre zöld.
- [ ] **Critical**: a holdout test set **post-2024 adat** (leakage mitigation dokumentálva).

---

## ✨ Előnyök

- **Zero-shot** = nincs training cost, csak inference.
- **Sample-based quantile** = természetes uncertainty quantification (Chronos, TimesFM, Moirai).
- **Reprezentatív multimodell benchmark** — ritka portfolio asset.
- **CV gold**: 2026-ban ez **forefront**.

## ⚠️ Hátrányok

- **Méret**: Chronos-Large 3GB GPU RAM, Moirai-Large ugyanennyi.
- **Lassú CPU-n**: large modellek 1–3 sec/inference.
- **Library API instabil**: Chronos minor verziók közt is törhet.
- **Exogenous limitált**: csak Moirai natív, TimeGPT API-n keresztül.
- **Black-box**: nehéz debug-olni miért rossz egy adott időpontra.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| **DATA LEAKAGE** — pretrain átfedés public benchmarkkal | **Post-2024 adat KÖTELEZŐ** + dokumentáld a riportban |
| **GPU OOM** Chronos-Large + Moirai-Large egyszerre | Külön process-ben fuss, model unload (`del pipeline; gc.collect()`) |
| **TimeGPT API down** vagy költség elszáll | Wrap `try/except`, default skip |
| **Library import error** Windows-on (Moirai linux-prefferred) | WSL2 vagy Docker container |
| **HuggingFace gated model** rate limit | `huggingface-cli login`, cache `~/.cache/huggingface/` |
| **Sample variance** kevés `num_samples`-szel | Min. 100 sample quantile estimation-höz |
| **Context truncation** (Chronos 512 token) | Ha heti adat kell, downsample-elj daily-re |

---

## 🎯 Várható eredmény (sanity check)

| Modell | MASE (HU 24h, post-2024 holdout) | p95 latency |
|--------|----------------------------------|-------------|
| Chronos-T5-Large | ~0.40–0.50 | 1000–2000ms |
| TimesFM-2.0 | ~0.42–0.52 | 600–1000ms |
| Moirai-Large | **~0.38–0.48** | 700–1200ms (with exog!) |
| TimeGPT | ~0.40–0.50 | API latency (300–800ms) |

**Várható konklúzió**: Moirai nyer (exog support), de **LightGBM tuned (Sprint 3)** 100× gyorsabb 5–10% MASE penalty-vel.

---

## 🔗 Következő lépés

→ [10_sprint6_conformal_reconciliation.md](10_sprint6_conformal_reconciliation.md)
