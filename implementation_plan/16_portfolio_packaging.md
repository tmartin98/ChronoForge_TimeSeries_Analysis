# 16 — Portfolio Packaging & Interview Prep

> **Status**: post-MVP checklist
> **Cél**: a kész projektből **maximális CV-impact** kihozása

---

## 📝 CV bullet javaslatok

Válassz 2–3-at az alábbiakból (max 4 sor a CV-n):

- *"Built **ChronoForge**: end-to-end forecasting benchmark platform comparing 4 foundation models (Chronos, TimesFM, Moirai, TimeGPT) against classical and ML baselines on energy and sports datasets."*
- *"Implemented walk-forward CV, **Diebold-Mariano significance testing**, **EnbPI conformal intervals**, and **MinT hierarchical reconciliation** across 12+ models with statistically validated comparisons."*
- *"Deployed Flask + Jinja2 dashboard with HTMX-driven interactive comparison UI; full CI/CD with weekly automated benchmark re-runs."*
- *"Demonstrated that tuned LightGBM achieves **<10% MASE penalty vs. Moirai-Large foundation model at 90× lower latency** on EU day-ahead energy prices."*
- *"Designed adapter-pattern model zoo supporting 12 forecasters under unified `BaseForecaster` API; reproducible via single-command Docker deploy."*

## 🎙️ Elevator pitch (60 sec)

> *"ChronoForge egy time-series forecasting benchmark, amit azért építettem, hogy meg tudjam ítélni: a 2024–2026-os foundation modellek — Chronos, TimesFM, Moirai — tényleg lecserélik-e a klasszikus baseline-okat. Két domain-en, energiapiacon és NHL-meccsadaton mértem őket walk-forward CV-vel, Diebold-Mariano teszttel és EnbPI conformal intervals-szel. Az eredmény árnyalt: a foundation modellek nyernek cold-start és regime-shift szcenárióban, de a LightGBM tuned 100× gyorsabb és <7% MASE penalty-vel hozza ugyanazt stabil regime-en. A teljes pipeline reprodukálható egy `docker compose up`-pal, és egy Flask dashboard-on élőben kipróbálható."*

---

## 📄 README struktúra (max 1.5 képernyő)

1. **Hero**: animated GIF a dashboard-ról (10–15 sec loop).
2. **TL;DR**: 3 mondat + headline metric. Pl. *"Tuned LightGBM beats Chronos-T5-Large at 90× lower latency on EU energy prices."*
3. **Architecture**: mermaid diagram (GitHub natívan rendereli).
4. **Results**: leaderboard táblázat + 1 plot.
5. **Tech stack badges**: shields.io badges row.
6. **Quickstart**: `docker compose up`.
7. **Deep dive links**: `implementation_plan/`, `docs/results.md`, blog post.

---

## 🎥 Demo videó (5–8 perc)

| Idő | Tartalom |
|-----|----------|
| 0:00–0:30 | Intro: probléma + miért érdekes (foundation TS hype) |
| 0:30–2:00 | Architecture walkthrough (HLD diagram) |
| 2:00–4:00 | Live dashboard demo, model switching |
| 4:00–5:30 | Eval report deep dive (DM teszt, MCB plot) |
| 5:30–6:30 | Code highlight: BaseForecaster adapter pattern |
| 6:30–7:30 | Findings: "LightGBM hard to beat" |
| 7:30–8:00 | Outro + GitHub + LinkedIn link |

**Eszközök**: OBS Studio + DaVinci Resolve (ingyenes).
**Publikálás**: YouTube unlisted → README-be embed.

---

## 💼 Interjú kérdés-anticipáció

### Általános (várt)
- **„Mit tanultál ebből?"** → "A foundation TS modellek hype-on túli teljesítményét, hogy LightGBM tuned hihetetlenül erős baseline marad, és hogy a statisztikai szignifikancia tesztelés nélkül a benchmark eredmények félrevezetőek."
- **„Mit csinálnál másképp?"** → "Korábban implementálnám a conformal predictiont — sok modell decision a coverage-ből származott. Plus, fine-tune-olnám a Chronost LoRA-val a magyar energiapiacra."

### Technikai mély
- **„Hogyan kezelted a data leakage rizikóját foundation modelleknél?"**
- **„Mi a különbség split conformal és EnbPI között? Mikor melyiket?"**
- **„Miért MinT és nem BottomUp reconciliation?"**
- **„Hogyan biztosítottad a walk-forward CV-ben, hogy ne legyen target leakage?"**
- **„Diebold-Mariano teszt feltételezései — milyenek? Mikor sérülnek?"**

### Üzleti
- **„Ha holnap kéne deploy-olni egy energiakereskedő cégnél, mit használnál?"** → "LightGBM ensemble Moirai-jal regime-detector mögé. EnbPI conformal a risk-aware bidding-hez. P95 latency < 50ms."
- **„Mennyibe kerülne ezt scale-elni 1000 időszériára?"**

---

## 🌐 LinkedIn post sablon

```
🚀 New project: ChronoForge — benchmarking 2024–2026 time-series foundation models

I spent the last [N] weeks building a rigorous comparison of foundation TS models
(Chronos, TimesFM, Moirai, TimeGPT) against classical baselines (LightGBM, TFT)
on Hungarian energy prices and NHL game data.

Key finding: tuned LightGBM achieves <10% MASE penalty vs. Moirai-Large foundation
model at 90× lower latency. The hype is real, but engineering matters more.

🔗 Live demo: chronoforge.fly.dev
🔗 GitHub: github.com/your-handle/chronoforge
🔗 Blog post: [link]

Stack: Polars · DuckDB · MLflow · HuggingFace · MAPIE · Flask · HTMX

#DataScience #MLOps #TimeSeries #ForecastingFoundationModels #OpenSource
```

---

## ✍️ Blog post (opcionális, **óriási boost**)

### Cím-ötletek
1. *"Do TS Foundation Models actually beat LightGBM? I benchmarked 12 of them"*
2. *"Building ChronoForge: A 3-month deep dive into time-series benchmarking"*
3. *"The most unexpected finding from benchmarking Chronos/TimesFM/Moirai on energy data"*

### Outline (~2000 szó)
1. Motivation: why this project.
2. Architecture overview.
3. Dataset selection rationale.
4. Methodology: walk-forward CV, DM test, EnbPI.
5. **Results** (the meat — leaderboard, charts).
6. Surprises + counterintuitive findings.
7. Production recommendation.
8. Lessons learned.

**Platform**: dev.to (free, dev audience) vagy Medium (broader reach).

---

## 💰 Költségbecslés (referencia)

| Tétel | Költség / hó | Megjegyzés |
|-------|-------------:|------------|
| GitHub | $0 | Public repo |
| MLflow self-host | $0 | Docker container |
| Fly.io / Render free tier | $0 | Cold start vállalva |
| Hosting upgrade (opcionális) | $5–10 | Always-on |
| Vast.ai GPU bérlés (eval-okhoz) | $3–10 / eval | RTX 4090 ~$0.4/h |
| TimeGPT credits (opcionális) | $0 → $20 | 1000 forecast / hó free |
| Domain (opcionális) | $1 / mo | chronoforge.dev |
| **MVP összesen** | **$0–15 / hó** | |

---

## ✅ Pre-interjú checklist

- [ ] Live demo URL fent van, 24h-án belül teszteltem (nem cold start hibás).
- [ ] Lokál Docker compose backup működik (interview safety).
- [ ] GitHub README friss, badges zöldek.
- [ ] Demo videó kéznél (linkelve / megnyitva).
- [ ] Leaderboard tábla ami fejből megy (top 3 model + metrika).
- [ ] 2-3 mondatos "surprising finding" — interjún erre rákérdeznek.
- [ ] Architecture diagram kinyomtatva / second screenen — gyors ábrázolhatóság.
- [ ] CV bullet pontok internalizálva.

---

## 🚀 Post-MVP továbbfejlesztések (CV-frissítéshez)

### Phase 2
- Foundation modell **LoRA fine-tuning** (Chronos-bolt mini → custom domain).
- Ensemble strategies (stacking, weighted average tanult súlyokkal).
- Multi-horizon joint optimization (sem direct, sem recursive — joint).
- Probabilisztikus reconciliation (Panagiotelis et al. 2023).
- Online learning: TFT/N-BEATS incremental retraining.

### Phase 3 (kutatási)
- TimeGPT-szintű **custom foundation model** kis méretben pretraining-elve magyar energiapiacra.
- **Causal feature attribution** SHAP-pal idősoros modellen.
- **Counterfactual scenarios**: "mi lett volna ha a gáz ár nem ugrik?" (causal + forecasting).

### Integrációk
- **Hockey platformmal**: NHL forecast widget a meglévő YOLOv12 platformban.
- **Hitelminősítő szoftverhez**: ügyfél cash-flow forecasting modul.

---

## 🔗 Záró gondolat

A ChronoForge **nem azért készül, hogy kódot írj** — azért készül, hogy **olyan beszélgetésre** legyél képes egy senior DS interjún, ahol **te vagy a domain expert** abban a kérdésben, hogy *működnek-e* a TS foundation modellek éles környezetben.

Ha végigvitted, **te leszel az a jelölt**, aki nem hype-ot olvas, hanem **mért** valamit.

🎯 Sok sikert!
