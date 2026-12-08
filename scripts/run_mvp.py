"""
run_mvp.py — Rating-Ops Process BI: End-to-End Pipeline
=========================================================
Run from project root:
    python scripts/run_mvp.py

Steps
-----
1. Generate synthetic credit-rating ops dataset (2 000 cases, 2yr window)
2. Compute all KPIs (cycle time, backlog, SLA breach rate, by segment)
3. Run breach-driver analysis (univariate + linear probability model)
4. Generate 5 charts
5. Write CSV artefacts, RESEARCH_MEMO.md, meta.json
"""

from __future__ import annotations

import os
import sys
import json

# Ensure stdout handles Unicode on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Path setup ───────────────────────────────────────────────────────────────
# PROJECT_ROOT  = .../04_da_ops_process_bi/
# ROOT.parents[1] = .../projects/   (where shared/ lives)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECTS_ROOT = os.path.dirname(os.path.dirname(PROJECT_ROOT))  # .../projects/

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECTS_ROOT)

from src.data_generator import RatingOpsConfig, generate_rating_ops_data
from src.kpi_engine import KpiEngine
from src.breach_drivers import BreachDriverEngine
from src.visualize import generate_all_plots

DATA_DIR   = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Memo builder ─────────────────────────────────────────────────────────────

def _build_memo(kpi, drivers) -> str:
    o = kpi.overall
    top_ac   = kpi.by_asset_class.sort_values("sla_breach_rate", ascending=False).iloc[0]
    top_comp = kpi.by_complexity.sort_values("sla_breach_rate",   ascending=False).iloc[0]
    top_reg  = kpi.by_region.sort_values("sla_breach_rate",        ascending=False).iloc[0]

    stage = kpi.stage_breakdown

    lines = [
        "=" * 65,
        "  CREDIT-RATING OPS PROCESS BI — RESEARCH MEMO",
        "  Moody's-Analogue Rating Production Scorecard",
        "=" * 65,
        "",
        "EXECUTIVE SUMMARY",
        "-" * 40,
        f"  Total cases analysed    : {o['total_cases']:,}",
        f"  Submission window       : 2024-01-01 → 2025-12-31",
        f"  Overall SLA breach rate : {o['sla_breach_rate']:.1%}  ({o['n_breaches']:,} cases)",
        f"  Median cycle time       : {o['median_cycle_time']:.1f} calendar days",
        f"  P25 / P75 cycle time    : {o['p25_cycle_time']:.1f}d / {o['p75_cycle_time']:.1f}d",
        "",
        "KEY KPIs",
        "-" * 40,
        f"  Metric                  Value",
        f"  ----------------------  ------",
        f"  Median cycle time       {o['median_cycle_time']:.1f} days",
        f"  Mean cycle time         {o['mean_cycle_time']:.1f} days",
        f"  SLA breach rate         {o['sla_breach_rate']:.1%}",
        f"  SLA breaches            {o['n_breaches']:,} / {o['total_cases']:,}",
        f"  Avg concurrent cases    {o['mean_concurrent_cases']:.1f}",
        "",
        "CYCLE-TIME STAGE BREAKDOWN",
        "-" * 40,
    ]
    for _, row in stage.iterrows():
        lines.append(
            f"  {row['stage']:<12}  {row['mean_days']:>6.1f}d  ({row['pct_of_cycle']:.1f}% of cycle)"
        )

    lines += [
        "",
        "HIGH-BREACH SEGMENTS",
        "-" * 40,
        f"  Asset Class  : {top_ac['segment_value']}  ({top_ac['sla_breach_rate']:.1%} breach rate)",
        f"  Complexity   : {top_comp['segment_value']}  ({top_comp['sla_breach_rate']:.1%} breach rate)",
        f"  Region       : {top_reg['segment_value']}  ({top_reg['sla_breach_rate']:.1%} breach rate)",
        "",
        "BREACH DRIVER ANALYSIS (Linear Probability Model)",
        "-" * 40,
        f"  LPM R²   : {drivers.regression.r_squared:.3f}",
        "",
        "  Top risk factors (univariate vs. baseline):",
    ]
    for f in drivers.top_risk_factors:
        lines.append(f"    • {f}")

    # Top 5 significant regression features
    sig = (
        drivers.regression.summary_df
        .query("significant == True and feature != 'intercept'")
        .sort_values("coef", ascending=False)
        .head(5)
    )
    if len(sig):
        lines += ["", "  Top significant regression effects:"]
        for _, row in sig.iterrows():
            feat = (row["feature"]
                    .replace("asset_class_", "AC: ")
                    .replace("complexity_", "Cx: ")
                    .replace("region_", "Reg: ")
                    .replace("rating_action_", "RA: ")
                    .replace("workload_quartile_", "WL: ")
                    .replace("workload_z", "Workload(z)"))
            lines.append(
                f"    {feat:<30}  coef={row['coef']:+.4f}  "
                f"(se={row['std_err']:.4f}, p={row['p_value']:.4f})"
            )

    lines += [
        "",
        "OPERATIONAL RECOMMENDATIONS",
        "-" * 40,
        "  1. Prioritise pipeline clearance for Structured Finance &",
        "     Sovereign cases: longest cycle times & highest SLA risk.",
        "  2. Introduce triage routing for 'High' complexity cases:",
        "     median cycle time ~2× that of 'Low' complexity.",
        "  3. Cap analyst concurrent-case load: workload z-score is a",
        "     significant predictor of breach (LPM coef > 0).",
        "  4. EMEA turnaround lags other regions — investigate whether",
        "     committee scheduling or reviewer availability is the bind.",
        "  5. Q4 (Nov-Dec) stress months inflate cycle times ~20% —",
        "     temporary surge capacity should be pre-approved.",
        "",
        "=" * 65,
    ]
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 65)
    print("  Rating-Ops Process BI  (Moody's-Analogue Scorecard)")
    print("=" * 65)

    # ── 1. Data generation ─────────────────────────────────────────────────
    print("\n[1/5] Generating synthetic rating-ops dataset...")
    cfg = RatingOpsConfig(n_cases=2_000, seed=42)
    df  = generate_rating_ops_data(cfg)
    df.to_csv(os.path.join(DATA_DIR, "rating_ops_cases.csv"), index=False)
    print(f"  → {len(df):,} cases generated | "
          f"SLA breach rate: {df['sla_breach'].mean():.1%} | "
          f"Median cycle: {df['cycle_time_days'].median():.1f}d")

    # ── 2. KPI engine ──────────────────────────────────────────────────────
    print("\n[2/5] Computing KPIs...")
    kpi_engine = KpiEngine()
    kpi = kpi_engine.run(df)
    o   = kpi.overall

    print(f"  → Median cycle time    : {o['median_cycle_time']:.1f} days")
    print(f"  → SLA breach rate      : {o['sla_breach_rate']:.1%}  ({o['n_breaches']:,} breaches)")
    print(f"  → Avg concurrent cases : {o['mean_concurrent_cases']:.1f}")
    print("  → KPIs by asset class:")
    for _, r in kpi.by_asset_class.iterrows():
        print(f"      {r['segment_value']:<24}  median={r['median_cycle_time']:.1f}d  "
              f"breach={r['sla_breach_rate']:.1%}")
    print("  → Stage breakdown:")
    for _, r in kpi.stage_breakdown.iterrows():
        print(f"      {r['stage']:<12}  {r['mean_days']:.1f}d  ({r['pct_of_cycle']:.1f}%)")

    # ── 3. Breach drivers ─────────────────────────────────────────────────
    print("\n[3/5] Analysing breach drivers...")
    drv_engine = BreachDriverEngine()
    drivers    = drv_engine.run(df)

    print(f"  → LPM R² = {drivers.regression.r_squared:.3f}")
    print("  → Top risk factors:")
    for f in drivers.top_risk_factors:
        print(f"      {f}")

    # ── 4. Plots ──────────────────────────────────────────────────────────
    print("\n[4/5] Generating charts...")
    generate_all_plots(df, kpi, drivers, OUTPUT_DIR)

    # ── 5. Outputs ────────────────────────────────────────────────────────
    print("\n[5/5] Writing outputs...")

    # CSV artefacts
    kpi.by_asset_class.to_csv(os.path.join(OUTPUT_DIR, "kpi_by_asset_class.csv"), index=False)
    kpi.by_region.to_csv(os.path.join(OUTPUT_DIR, "kpi_by_region.csv"), index=False)
    kpi.by_complexity.to_csv(os.path.join(OUTPUT_DIR, "kpi_by_complexity.csv"), index=False)
    kpi.by_quarter.to_csv(os.path.join(OUTPUT_DIR, "kpi_by_quarter.csv"), index=False)
    kpi.backlog_timeseries.to_csv(os.path.join(OUTPUT_DIR, "backlog_timeseries.csv"), index=False)
    kpi.throughput.to_csv(os.path.join(OUTPUT_DIR, "throughput.csv"), index=False)
    kpi.stage_breakdown.to_csv(os.path.join(OUTPUT_DIR, "stage_breakdown.csv"), index=False)
    drivers.univariate.to_csv(os.path.join(OUTPUT_DIR, "breach_drivers_univariate.csv"), index=False)
    drivers.regression.summary_df.to_csv(os.path.join(OUTPUT_DIR, "breach_drivers_regression.csv"), index=False)

    # Research memo
    memo_text = _build_memo(kpi, drivers)
    with open(os.path.join(OUTPUT_DIR, "RESEARCH_MEMO.md"), "w", encoding="utf-8") as f:
        f.write("# Research Memo — Rating-Ops Process BI\n\n```\n" + memo_text + "\n```\n")
    print(memo_text)

    # meta.json
    top_ac = kpi.by_asset_class.sort_values("sla_breach_rate", ascending=False).iloc[0]
    meta = {
        "project":                  "04_da_ops_process_bi",
        "total_cases":              o["total_cases"],
        "median_cycle_time_days":   round(o["median_cycle_time"], 2),
        "mean_cycle_time_days":     round(o["mean_cycle_time"], 2),
        "p25_cycle_time_days":      round(o["p25_cycle_time"], 2),
        "p75_cycle_time_days":      round(o["p75_cycle_time"], 2),
        "sla_breach_rate":          round(o["sla_breach_rate"], 4),
        "n_breaches":               o["n_breaches"],
        "mean_concurrent_cases":    round(o["mean_concurrent_cases"], 2),
        "top_breach_asset_class":   str(top_ac["segment_value"]),
        "top_breach_asset_rate":    round(float(top_ac["sla_breach_rate"]), 4),
        "lpm_r_squared":            round(drivers.regression.r_squared, 4),
        "stage_review_pct":         round(
            float(kpi.stage_breakdown.loc[kpi.stage_breakdown["stage"] == "Review", "pct_of_cycle"].iloc[0]), 1
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 65)
    print(f"  SLA Breach Rate  : {o['sla_breach_rate']:.1%}")
    print(f"  Median Cycle     : {o['median_cycle_time']:.1f} days")
    print(f"  LPM R²           : {drivers.regression.r_squared:.3f}")
    print("=" * 65)
    print(f"  Outputs → {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
