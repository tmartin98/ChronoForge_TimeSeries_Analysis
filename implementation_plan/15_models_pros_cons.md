# 15 — Modellenkénti előny/hátrány elemzés

> **Status**: reference dokumentum
> **Cél**: minden modellnek **mikor** használjuk, **miért**, és **mi a trade-off**

---

## 📊 Összesítő mátrix

| Modell | Típus | Exog | Quantile native | Zero-shot | Tuning |
|--------|-------|:---:|:---:|:---:|:---:|
| Naive / SeasonalNaive | Baseline | ❌ | ❌ | ✅ | ❌ |
| AutoARIMA | Statistical | ✅ | bootstrap | ❌ | ❌ |
| AutoETS | Statistical | ❌ | ✅ | ❌ | ❌ |
| LightGBM (mlforecast) | ML | ✅ | quantile loss | ❌ | ✅ |
| N-BEATS | DL | ❌ | ❌ | ❌ | ✅ |
| NHITS | DL | ✅ | ✅ | ❌ | ✅ |
| TFT | DL | ✅ | ✅ | ❌ | ✅ (drága) |
| PatchTST | DL | ✅ | ❌ | ❌ | ✅ |
| **Chronos-T5-Large** | Foundation | ❌ | sample-based | ✅ | opcionális |
| **TimesFM-2.0** | Foundation | korlátozott | ✅ | ✅ | opcionális |
| **Moirai-Large** | Foundation | ✅ | ✅ | ✅ | opcionális |
| **TimeGPT** | Foundation (API) | ✅ | ✅ | ✅ | API fine-tune |

---

## 🤖 Foundation modellek

### Chronos (Amazon, T5-based)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| Jó zero-shot teljesítmény széles domain-en | Univariate only (exogénhez külön trükk) |
| Sample-based quantile → természetes uncertainty | T5-Large 700M paraméter — lassú CPU-n |
| HuggingFace ökoszisztéma, könnyű load | Long context truncation (512 token) |
| Aktívan karbantartott (AWS) | Pretrain corpus átfedhet benchmarkokkal |

**Mikor**: cold start, gyors prototípus, ahol nincs exog feature.

### TimesFM (Google, decoder-only)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| Hosszabb context (2048) | Korlátozott exog support |
| Skálázódó multivariate (2.0) | Új library, kisebb community |
| Multi-horizon natívan | JAX/PyTorch verziók zavara |

**Mikor**: hosszú historikus context, többváltozós forecasting.

### Moirai (Salesforce, masked encoder)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| **Multivariate + exogenous natív** | GluonTS-szerű API → meredekebb learning curve |
| Multi-frequency (hourly/daily/monthly egy modellben) | Inference batch tuning trükkös |
| Patch-based, jó hosszú szekvenciára | Nehézkesebb Windows install |

**Mikor**: amikor van értékes exogén feature (energia + weather). **A projektben várhatóan ez nyer.**

### TimeGPT (Nixtla, API)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| Plug-and-play, nincs infra | Fizetős credit, vendor lock-in |
| Anomaly detection bonus | Closed source, nem reprodukálható |
| Exog változó támogatás | Adat 3rd party-hoz megy (compliance!) |

**Mikor**: csak demonstration célból. Nem éles dependency.

---

## 🧠 Klasszikus ML / DL

### LightGBM (mlforecast)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| **Brutálisan gyors** training + inference | Kézi feature engineering kell |
| Exog változók könnyű | Long-horizon multi-step error accumul. |
| Quantile loss → natív intervals | Nem captures complex nonlinear temporal dynamics |
| Reprodukálható, kicsi modell (MB) | Tuning idő-igényes |

**Mikor**: production baseline. **A projekt várt "rejtett győztese"** — versenyez foundation modellekkel ~10% MASE penalty-vel, **100× gyorsabban**.

### N-BEATS / NHITS
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| Pure neural, no feature engineering | N-BEATS univariate, no exog |
| Interpretable basis decomposition | Training idő, GPU preferred |
| NHITS: hierarchikus interpoláció → long horizon erős | NHITS exog kicsit fragile |

**Mikor**: ha sok adat van + GPU. Komoly DL baseline.

### TFT (Temporal Fusion Transformer)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| **Best-in-class interpretability** (attention weights!) | **Lassú training**, GPU heavy |
| Static + known future + observed past covariates külön | HPO kritikus, érzékeny |
| Native quantile output | Production deploy bonyolult |

**Mikor**: interpretability fontos (regulált környezet). Cool factor a portfolio-ban.

### PatchTST
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| State-of-the-art a M4/M5-szerű benchmarkokon | Pretty new, ecosystem fragmented |
| Hosszú context skálázható (patching) | Pure point forecast (quantile-ot külön) |
| Multivariate channel-independent | Memory-igény nagy context-tel |

**Mikor**: long horizon (168h+), hosszú context (1024+).

---

## 📐 Statisztikai

### ARIMA / ETS (statsforecast)
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| Statisztikai elmélet → magyarázható | Per-series fit → sok seriesre lassú |
| Kis adatigény | Nemlineáris pattern-eket nem fog meg |
| Konfidencia-intervallum natív (ETS) | Hosszú horizon-on degradál |
| Numba-JIT → meglepően gyors | AutoARIMA seasonal=168 lassú |

**Mikor**: kötelező baseline (sanity check). Néha meglepő nyertes egyszerű seriesen.

### Naive / SeasonalNaive
| ✅ Pro | ❌ Kontra |
|--------|-----------|
| **MASE számolás alapja** | Nem informatív önmagában |
| 1ms latency | — |
| Néha legyőzi a "komoly" modelleket | — |

**Mikor**: **mindig**. Skála-referenciaként.

---

## 🎯 Foundation vs. Classical — Összesített nézet

| Szempont | Foundation nyer | Klasszikus/ML nyer |
|----------|-----------------|-------------------|
| **Cold start** (kevés history) | ✅ Zero-shot | ❌ Insufficient data |
| **Hot regime** (sok history, stabil) | ❌ | ✅ Specialized fits better |
| **Exogenous változók** | Korlátozott (kivéve Moirai) | ✅ |
| **Latency** | ❌ 500–2000ms | ✅ 5–50ms |
| **Memória** | ❌ GB-os | ✅ MB-os |
| **Hosszú horizon** | Vegyes | Vegyes |
| **Probabilisztikus kimenet** | ✅ Native sampling | Quantile loss/conformal |
| **Tuning effort** | ✅ None (zero-shot) | ❌ HPO szükséges |
| **Interpretability** | ❌ Black-box | ✅ (LightGBM SHAP, TFT attention) |
| **Hardware igény** | GPU preferred | CPU OK |
| **Carbon footprint** | Magas | Alacsony |

---

## 💡 Várható projekt-konklúzió (előre megfogalmazott narratíva)

> A foundation modellek **nyerni fognak** cold-start és regime-shift szegmenseken (energiakrízis, COVID); a klasszikus ML (LightGBM + jó feature engineering) **nyer** stabil, exog-rich környezetben.
>
> Az **ensemble** (foundation + LightGBM weighted average) valószínűleg felülmúlja mindkettőt 5–15%-kal MASE-ban.
>
> **Production rekomendáció**: kezdj LightGBM-mel (jó price/performance), monitor coverage drift-et, switch-elj Moirai-ra ha regime shift detektálva.

---

## 🔗 Visszacsatolás

Ezek a pro/kontra-k segítenek a **Sprint 11 evaluation report**-ban a `Recommendation` szekció megírásához. Lásd [11_sprint7_evaluation.md](11_sprint7_evaluation.md).
