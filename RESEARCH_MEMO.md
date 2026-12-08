# Rating-Ops Process BI — Research Memo

**Project:** `04_da_ops_process_bi` · Credit-Rating Production Scorecard (Moody's-Analogue)  
**Date:** December 2026 · 2,000 synthetic cases · 2024–2025 submission window

---

## Executive Summary

This project models the full rating-production pipeline — **submit → review → committee → publish** — generating a synthetic ops dataset and computing cycle-time / SLA BI for a credit-rating agency.

| KPI | Value |
|-----|-------|
| Median cycle time | **35.3 days** |
| Mean cycle time | 40.6 days |
| IQR (P25–P75) | 24.6d – 50.2d |
| **SLA breach rate** | **48.3 %** (966 / 2,000 cases) |
| Avg analyst concurrent load | 11.4 cases |
| LPM R² (breach drivers) | **0.299** |

---

## Pipeline Stage Breakdown

| Stage | Mean Days | % of Cycle |
|-------|-----------|------------|
| Queue (submit→review start) | 5.6 d | 13.7 % |
| Review | 17.3 d | 42.6 % |
| Committee | 12.0 d | 29.5 % |
| Publish | 5.8 d | 14.2 % |

> **Review + Committee = 72 % of total cycle time** — the primary locus for SLA intervention.

---

## High-Breach Segments

| Dimension | Worst segment | Breach rate |
|-----------|---------------|-------------|
| Asset Class | Structured Finance | ~49 % |
| Region | APAC | ~49 % |
| Rating Action | **Downgrade** | ~78 % |
| Rating Action | **New Rating** | ~70 % |

---

## Breach Driver Analysis

Linear Probability Model (OLS) on breach indicator with dummies for
asset class, complexity, region, rating action, and workload quartile.

**Top significant effects (at α = 5 %):**

| Feature | Coefficient (pp) | p-value |
|---------|-----------------|---------|
| RA: Downgrade | +47.1 | < 0.001 |
| RA: New Rating | +40.5 | < 0.001 |
| RA: Upgrade | +23.9 | < 0.001 |
| Workload (z-score) | +15.4 | < 0.001 |
| RA: Watch | −8.0 | 0.011 |

> **Rating action type** is the dominant breach driver — Downgrades and New Ratings require extra scrutiny and often run over SLA. **Analyst workload** is independently significant.

---

## Operational Recommendations

1. **Fast-track Downgrades & New Ratings** — introduce dedicated reviewer pools or escalation triggers for these action types.
2. **Cap concurrent analyst load** at ~8 cases; workload z-score is a strongly significant predictor (coef +0.15, p < 0.001).
3. **Committee scheduling reform** — committee stage averages 12 days (30 % of cycle); pre-scheduled slots would reduce queue build-up.
4. **EMEA/APAC region focus** — both regions show slightly elevated breach vs. Americas; investigate reviewer availability gaps.
5. **Q4 surge planning** — Nov–Dec submissions incur +20 % cycle time due to year-end committee constraints.

---

## Artefacts

| File | Description |
|------|-------------|
| `outputs/RESEARCH_MEMO.md` | Full research memo |
| `outputs/meta.json` | Key KPI summary (machine-readable) |
| `outputs/cycle_time_distribution.png` | Cycle-time histogram + box by complexity |
| `outputs/breach_by_segment.png` | SLA breach rate by asset class & complexity |
| `outputs/backlog_trend.png` | Monthly open-case backlog time-series |
| `outputs/stage_breakdown.png` | Stage-level duration bar + pie chart |
| `outputs/breach_drivers.png` | Regression coefficient plot (LPM) |
| `outputs/kpi_by_*.csv` | Segment-level KPI tables |
| `data/rating_ops_cases.csv` | Full synthetic case dataset |

---

*Run `python scripts/run_mvp.py` to regenerate all outputs.  
Run `streamlit run app/dashboard.py` to launch the interactive ops scorecard.*
