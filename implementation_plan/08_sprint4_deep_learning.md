# 08 — Sprint 4: Deep Learning modellek

> **Status**: not-started
> **Becsült munkamennyiség**: ~20 óra (GPU nélkül több)
> **Előfeltétel**: [07_sprint3_baselines.md](07_sprint3_baselines.md)

---

## 🎯 Cél

N-BEATS, NHITS, TFT, PatchTST integrálva a `BaseForecaster` interfész mögé `neuralforecast` library-vel. GPU-detect + CPU fallback. Hydra config + Optuna HPO limitált budget-tel.

## 📋 Előfeltételek

- Sprint 3 baseline-ok futnak (összehasonlításhoz).
- (Opcionális, de erősen ajánlott): CUDA GPU vagy vast.ai bérelt instance.

---

## 🪜 Lépések

### 1. Neuralforecast install + GPU detect
```powershell
uv add neuralforecast
```
```python
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
```

### 2. N-BEATS adapter
`src/chronoforge/models/nbeats_model.py`:
```python
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS

class NBEATSForecaster(BaseForecaster):
    def __init__(self, input_size=168, horizon=24, max_steps=500):
        self.model = NBEATS(input_size=input_size, h=horizon,
                            max_steps=max_steps, scaler_type="robust",
                            accelerator=device)
        self.nf = NeuralForecast(models=[self.model], freq="h")

    def fit(self, train: pl.DataFrame) -> None:
        self.nf.fit(df=train.to_pandas())

    def predict(self, horizon: int, exog_future=None) -> ForecastResult:
        # N-BEATS univariate only
        preds = self.nf.predict()
        return ForecastResult(point=pl.from_pandas(preds), ...)

    supports_exogenous = False
    supports_quantiles = False
```

### 3. NHITS adapter
- Hasonló N-BEATS-hez, de **supports_exogenous = True**.
- Quantile loss-szal **supports_quantiles = True**.

### 4. TFT adapter
```python
from neuralforecast.models import TFT
TFT(input_size=168, h=24,
    hidden_size=128, n_head=4,
    futr_exog_list=["temp_c", "wind_speed_ms"],
    hist_exog_list=["roll_mean_24h"],
    loss=DistributionLoss(distribution="Normal", level=[80, 90]),
    max_steps=300, scaler_type="robust",
    accelerator=device, precision="bf16-mixed")
```

⚠️ **TFT lassú** — kezdj 100 step-pel, majd növelj.

### 5. PatchTST adapter
```python
from neuralforecast.models import PatchTST
PatchTST(input_size=512, h=24, patch_len=16, stride=8,
         encoder_layers=3, hidden_size=128,
         max_steps=300, accelerator=device)
```

### 6. Hydra config
`config/model/tft.yaml`:
```yaml
_target_: chronoforge.models.tft_model.TFTForecaster
input_size: 168
horizon: 24
hidden_size: 128
n_head: 4
max_steps: 300
learning_rate: 1e-3
batch_size: 64
```

### 7. Mixed precision + early stopping
```python
from pytorch_lightning.callbacks import EarlyStopping
callbacks = [EarlyStopping(monitor="train_loss", patience=10)]
model = TFT(..., callbacks=callbacks, precision="bf16-mixed")
```

### 8. Optuna HPO (limited budget)
- **N-BEATS / NHITS / PatchTST**: 20 trial / modell.
- **TFT**: 10 trial (drága).
- Search space szűken: `hidden_size`, `learning_rate`, `dropout`.

### 9. MLflow integráció
- Loss curve mentés (`mlflow.log_metric` per epoch).
- Best checkpoint mentés (`mlflow.pytorch.log_model`).
- Predictions parquet artifact.

### 10. Smoke teszt szintetikus adaton
```python
def test_tft_smoke():
    synth = synthetic_hourly(2000)
    model = TFTForecaster(max_steps=5)
    model.fit(synth)
    result = model.predict(horizon=24)
    assert len(result.point) == 24
```

---

## ✅ Definition of Done

- [ ] N-BEATS, NHITS, TFT, PatchTST mind futnak end-to-end szintetikus adaton.
- [ ] MLflow runs láthatók, loss curve konvergál.
- [ ] Predict shape: `(horizon, n_series)`, nincs NaN.
- [ ] Hydra config + Optuna HPO eredménye logolva.
- [ ] Best DL modell **legalább SeasonalNaive-ot ver** (MASE < 0.9).

---

## ✨ Előnyök

- **`neuralforecast`** = egységes API mind a 4 modellhez → kevesebb glue code.
- **Mixed precision (bf16)** = 1.5–2× speedup TFT-n GPU-n.
- **NHITS** kiváló long-horizon-on (hierarchikus interpoláció).
- **TFT** = best interpretability (attention weights vizualizálhatók!).

## ⚠️ Hátrányok

- **CPU-only training**: TFT 8+ órát futhat — **vagy GPU, vagy csökkents step-et**.
- **Memory**: PatchTST nagy `input_size`-zal (512+) GPU RAM-igényes.
- **Reprodukálhatóság**: PyTorch nondeterminizmus — `pl.seed_everything(42)` segít, de nem garantál.
- **Hyperparam érzékenység**: TFT-nél a `hidden_size` és `n_head` interakció kritikus.

## ⚠️ Sprint-specifikus rizikók

| Rizikó | Mitigáció |
|--------|-----------|
| **CUDA OOM** TFT-nél | Csökkentsd `batch_size`-t, `hidden_size`-t; gradient accumulation |
| **Loss NaN** training közben | Gradient clipping (`gradient_clip_val=1.0`), learning rate csökkentés |
| **Túl lassú CPU training** | Vast.ai RTX 4090 ~$0.4/h, 4–6 óra elég TFT-re |
| **Library version conflict** `neuralforecast` vs. `pytorch-lightning` | Pin verziókat, ha kell külön env |
| **Determinizmus hiánya** | Log random seedet, de ne ígérj bit-exact reprodukciót |
| **Mixed precision instabil** régi GPU-n | bfloat16 csak Ampere+ — fallback fp32 |

---

## 🎯 Várható eredmény (sanity check)

| Modell | MASE (HU 24h) | Megjegyzés |
|--------|---------------|------------|
| N-BEATS | ~0.50–0.60 | OK, no exog |
| NHITS | ~0.45–0.55 | Jobb mint N-BEATS exoggal |
| TFT | **~0.42–0.52** | Várt nyertes DL oldalon |
| PatchTST | ~0.45–0.55 | Hasonló NHITS-hez |

Ha LightGBM (Sprint 3) ezeknél jobb → ez **érdekes finding**, nem hiba! Dokumentáld.

---

## 🔗 Következő lépés

→ [09_sprint5_foundation_models.md](09_sprint5_foundation_models.md)
