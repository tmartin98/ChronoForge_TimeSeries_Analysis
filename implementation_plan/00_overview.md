# 00 — Overview, célok, sikerkritériumok

> **Status**: not-started
> **Olvasási idő**: ~10 perc
> **Előfeltétel**: nincs

---

## 🎯 Mit építünk?

**ChronoForge** egy end-to-end idősoros előrejelzési platform, amely **head-to-head** összehasonlítja a 2024–2026 közötti foundation modelleket (Chronos, TimeGPT, Moirai, TimesFM) a klasszikus state-of-the-art megoldásokkal (LightGBM, N-BEATS, Temporal Fusion Transformer) **több domain**-en keresztül.

## 💡 Mit demonstrálunk vele?

1. **Modern technikai mélység**: foundation model paradigm értése (zero-shot, few-shot, fine-tuning).
2. **Klasszikus DS skill**: feature engineering, gradient boosting, idősor-statisztika.
3. **Rigorózus evaluation**: nem hype, hanem számokkal alátámasztott modellválasztás.
4. **Production-ready gondolkodás**: MLOps pipeline, monitoring, conformal intervals, hierarchikus reconciliation.
5. **Üzleti értelmezhetőség**: nem csak MAPE számok, hanem költség-impact és bizonytalanság-kezelés.

## ⏰ Miért most (2026)?

- 2024–2025 robbant a TS foundation model szcéna: Chronos (Amazon, 2024), TimesFM (Google, 2024), Moirai (Salesforce, 2024), TimeGPT (Nixtla, 2023).
- 2026-ra **production-ready** szintre érkeztek, de **kevés** mérnök ért hozzájuk *valódi* benchmark szinten.
- HR/recruiter szempontból ez **„forefront of the field"** projekt — különösen MSc-szinten erős szignál.

## 🚀 Differenciátor a többi „forecasting projekt"-től

| Tipikus portfolio projekt | ChronoForge |
|---------------------------|-------------|
| 1 modell (Prophet) | 12+ modell head-to-head |
| Egyetlen Kaggle dataset | 2 domain, friss adat (post-2024) |
| MAPE számolás | DM teszt, MCB plot, bootstrap CI |
| „90% confidence interval" hand-wave | EnbPI conformal, kalibrált coverage |
| Jupyter notebook EOF | Flask dashboard live deploy |

---

## 📊 Üzleti célok

| # | Cél | Mérhető kimenet |
|---|-----|-----------------|
| B1 | Foundation modellek **valós teljesítményének** mérése zero-shot setupban | Min. 3 foundation model benchmarkolva 2 dataseten |
| B2 | Klasszikus baseline-ok kompetitív erejének demonstrálása | LightGBM modell <10%-on belül a legjobb foundation modelhez vagy verve azt |
| B3 | Kalibrált bizonytalansági intervallumok | Empirical coverage 90% ± 2% a target 90%-os intervallumra |
| B4 | Reprodukálható, production-ready pipeline | One-command deploy (Docker), CI/CD futtatható eval |

## 🔧 Technikai célok

| # | Cél | Mérhető kimenet |
|---|-----|-----------------|
| T1 | Multi-model orchestration framework | `forecast(model_name, series, horizon) → ForecastResult` egységes API |
| T2 | Statisztikailag szignifikáns összehasonlítás | Diebold-Mariano teszt, MCB plot |
| T3 | Hierarchikus reconciliation | MinT (Minimum Trace) optimal reconciliation implementálva |
| T4 | Latency benchmark | p50/p95/p99 inference latency per modell |

---

## ✅ Sikerkritériumok (project-szintű DoD)

- ✅ Min. 2 domain teljes pipeline-nal lefedve (energia + NHL).
- ✅ Min. 6 modell head-to-head: 3 foundation + 1 classical (ARIMA/ETS) + 2 ML (LightGBM, N-BEATS/TFT).
- ✅ Eval report (markdown + plot-ok) autogenerálva.
- ✅ Webapp deploy-olva (lokál Docker + Render/Railway/Fly.io).
- ✅ README + architektúra-diagram + 5–10 perces demo videó.
- ✅ Reprodukálhatóság: `make install && make eval` futtat mindent.

---

## ✨ Előnyök (miért éri meg ezt csinálni)

- **Egyedi a piacon**: a foundation TS modellek még friss téma — ritka portfolio elem.
- **Két iparág**: energia (komoly) + sport (kreatív) → szélesebb állásinterjú-spektrum.
- **Skill-stack diverzifikáció**: kombinálja a klasszikus DS-t a modern AI-jal.
- **Self-extending portfolio**: a meglévő hockey projektedre épít.
- **Open-source potential**: ha jól sikerül, public benchmark, GitHub stars.

## ⚠️ Hátrányok / valós trade-offok

- **Idő-igényes**: 10 sprint reális, nem 2 hét.
- **Compute-igény**: foundation modellek + DL HPO GPU nélkül lassú.
- **Scope creep veszély**: a 12 modell × 2 dataset könnyen explodálhat.
- **Library volatilitás**: foundation TS lib-ek gyorsan változnak — pin verziókat!

## 🚩 Top 3 projekt-szintű rizikó (részletek a [14_risks_register.md](14_risks_register.md)-ben)

1. **Scope creep** → MVP-t szigorúan tartani (4 modell × 1 dataset előbb).
2. **Foundation modell adat-leakage** → post-2024 adat kötelező.
3. **GPU hiány** → vast.ai bérlés eval-okhoz.

---

## 🔗 Következő lépés

→ Olvasd el a [01_use_case_and_data.md](01_use_case_and_data.md)-t a domain és adatforrás kiválasztásához.
