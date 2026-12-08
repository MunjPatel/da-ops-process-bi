"""
data_generator.py — Synthetic Credit-Rating Ops Dataset
=========================================================
Generates a realistic work-item / case lifecycle dataset modelling a
Moody's-style rating production pipeline:

    submit → review → committee → publish

Each case has:
  - Analyst, asset class, region, complexity, rating action
  - Stage-level timestamps (submit / review_start / review_end /
    committee_date / publish_date)
  - SLA threshold (days) derived from asset-class & complexity
  - Cycle-time (submit → publish) and per-stage durations
  - SLA breach flag

Design choices
--------------
* Complexity + asset class jointly drive base cycle time and SLA.
* Analyst workload (concurrent open cases) inflates cycle time.
* A "stress month" toggle adds seasonal surge (Q4-end rush).
* Seed-reproducible for deterministic KPIs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass
class RatingOpsConfig:
    n_cases: int = 2_000
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"          # submission window
    seed: int = 42

    # Asset-class mix (must sum to 1)
    asset_class_weights: dict = field(default_factory=lambda: {
        "Corporate":           0.35,
        "Structured Finance":  0.25,
        "Financial Institution": 0.18,
        "Sovereign":           0.12,
        "Municipal":           0.10,
    })

    # Rating action mix
    action_weights: dict = field(default_factory=lambda: {
        "New Rating":  0.20,
        "Affirm":      0.35,
        "Upgrade":     0.15,
        "Downgrade":   0.18,
        "Watch":       0.12,
    })

    # Region mix
    region_weights: dict = field(default_factory=lambda: {
        "Americas": 0.45,
        "EMEA":     0.35,
        "APAC":     0.20,
    })

    # Complexity mix
    complexity_weights: dict = field(default_factory=lambda: {
        "Low":    0.30,
        "Medium": 0.45,
        "High":   0.25,
    })

    n_analysts: int = 20          # pool of analyst IDs


# ── SLA lookup ───────────────────────────────────────────────────────────────

# Base SLA (calendar days submit→publish) by asset class
_ASSET_SLA_BASE: dict[str, int] = {
    "Corporate":             30,
    "Structured Finance":    45,
    "Financial Institution": 35,
    "Sovereign":             50,
    "Municipal":             28,
}

# Complexity multiplier on SLA (and base cycle time)
_COMPLEXITY_MULT: dict[str, float] = {
    "Low":    0.75,
    "Medium": 1.00,
    "High":   1.50,
}

# Rating-action modifier (downgrades & new ratings require extra scrutiny)
_ACTION_MULT: dict[str, float] = {
    "New Rating":  1.30,
    "Affirm":      0.90,
    "Upgrade":     1.10,
    "Downgrade":   1.40,
    "Watch":       0.80,
}


def _sla_days(asset_class: str, complexity: str) -> int:
    """Return SLA threshold in calendar days."""
    base = _ASSET_SLA_BASE[asset_class]
    mult = _COMPLEXITY_MULT[complexity]
    return max(10, int(round(base * mult)))


# ── Generator ────────────────────────────────────────────────────────────────

def generate_rating_ops_data(cfg: Optional[RatingOpsConfig] = None) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per rating case.

    Columns
    -------
    case_id            : str  (CR-XXXXX)
    submit_date        : date
    review_start_date  : date
    review_end_date    : date
    committee_date     : date
    publish_date       : date
    analyst_id         : str  (A01..A20)
    asset_class        : str
    region             : str
    complexity         : str
    rating_action      : str
    sla_days           : int   SLA threshold
    stage_queue_days   : float submit → review_start
    stage_review_days  : float review_start → review_end
    stage_committee_days: float review_end → committee_date
    stage_publish_days : float committee_date → publish_date
    cycle_time_days    : float submit → publish  (total)
    sla_breach         : int   1 if cycle_time_days > sla_days
    concurrent_cases   : int   analyst's open case count at submit (workload proxy)
    quarter            : str  (2024-Q1 … 2025-Q4)
    """
    if cfg is None:
        cfg = RatingOpsConfig()

    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_cases

    # ── Categorical assignments ──────────────────────────────────────────────
    asset_classes = list(cfg.asset_class_weights.keys())
    asset_wts     = np.array(list(cfg.asset_class_weights.values()))
    ac = rng.choice(asset_classes, size=n, p=asset_wts / asset_wts.sum())

    actions     = list(cfg.action_weights.keys())
    action_wts  = np.array(list(cfg.action_weights.values()))
    ra = rng.choice(actions, size=n, p=action_wts / action_wts.sum())

    regions    = list(cfg.region_weights.keys())
    region_wts = np.array(list(cfg.region_weights.values()))
    reg = rng.choice(regions, size=n, p=region_wts / region_wts.sum())

    complexities   = list(cfg.complexity_weights.keys())
    complexity_wts = np.array(list(cfg.complexity_weights.values()))
    comp = rng.choice(complexities, size=n, p=complexity_wts / complexity_wts.sum())

    analyst_ids = [f"A{i:02d}" for i in range(1, cfg.n_analysts + 1)]
    # Skew: some analysts handle more volume
    analyst_load_wts = rng.dirichlet(np.ones(cfg.n_analysts) * 0.8)
    analysts = rng.choice(analyst_ids, size=n, p=analyst_load_wts)

    # ── Submit dates: uniform over submission window ────────────────────────
    t0 = pd.Timestamp(cfg.start_date)
    t1 = pd.Timestamp(cfg.end_date)
    total_days = (t1 - t0).days
    submit_offsets = rng.integers(0, total_days, size=n)
    submit_dates = [t0 + pd.Timedelta(days=int(d)) for d in submit_offsets]

    # ── SLA & base cycle time ───────────────────────────────────────────────
    sla = np.array([_sla_days(a, c) for a, c in zip(ac, comp)])

    # Base cycle = 60 % of SLA, then scaled by action type.
    # Using 0.60 so that with log-normal noise (σ=0.30) and workload
    # effects, the realistic breach rate lands in the 25–45 % range.
    base_cycle = np.array([
        _ASSET_SLA_BASE[a] * _COMPLEXITY_MULT[c] * _ACTION_MULT[r] * 0.60
        for a, c, r in zip(ac, comp, ra)
    ])

    # ── Analyst workload: count concurrent open cases at submission time ────
    submit_ts = np.array(submit_offsets)
    concurrent = np.zeros(n, dtype=int)
    for i in range(n):
        # rough proxy: other cases by same analyst submitted within ±30d
        same_analyst = (analysts == analysts[i])
        near_submit  = np.abs(submit_ts - submit_ts[i]) <= 30
        concurrent[i] = int(np.sum(same_analyst & near_submit)) - 1  # exclude self
    concurrent = np.clip(concurrent, 0, 15)

    # Workload inflation: each concurrent case adds ~5 % to cycle time
    workload_mult = 1.0 + 0.05 * concurrent

    # ── Stress months: Nov-Dec surge adds +20 % ─────────────────────────────
    submit_months = np.array([d.month for d in submit_dates])
    stress_mult   = np.where(np.isin(submit_months, [11, 12]), 1.20, 1.00)

    # ── Actual total cycle time (log-normal noise around base) ──────────────
    sigma_log = 0.30   # realistic ~30 % CV
    total_mult = workload_mult * stress_mult
    loc_log    = np.log(base_cycle * total_mult) - 0.5 * sigma_log ** 2
    cycle_time = rng.lognormal(loc_log, sigma_log, size=n)
    cycle_time = np.clip(cycle_time, 3, 180)  # floor 3d, cap 6mo

    # ── Stage split: queue / review / committee / publish ───────────────────
    # Proportional fractions (Dirichlet per row gives natural variation)
    fracs = rng.dirichlet([1.0, 3.0, 2.0, 1.0], size=n)  # shape (n,4)
    stage_queue_days     = cycle_time * fracs[:, 0]
    stage_review_days    = cycle_time * fracs[:, 1]
    stage_committee_days = cycle_time * fracs[:, 2]
    stage_publish_days   = cycle_time * fracs[:, 3]

    # ── Build dates ─────────────────────────────────────────────────────────
    review_start_dates  = [submit_dates[i] + pd.Timedelta(days=float(stage_queue_days[i]))
                           for i in range(n)]
    review_end_dates    = [review_start_dates[i] + pd.Timedelta(days=float(stage_review_days[i]))
                           for i in range(n)]
    committee_dates     = [review_end_dates[i] + pd.Timedelta(days=float(stage_committee_days[i]))
                           for i in range(n)]
    publish_dates       = [committee_dates[i] + pd.Timedelta(days=float(stage_publish_days[i]))
                           for i in range(n)]

    # ── SLA breach ──────────────────────────────────────────────────────────
    sla_breach = (cycle_time > sla).astype(int)

    # ── Quarter of submission ────────────────────────────────────────────────
    quarters = [f"{d.year}-Q{(d.month - 1) // 3 + 1}" for d in submit_dates]

    df = pd.DataFrame({
        "case_id":               [f"CR-{i+1:05d}" for i in range(n)],
        "submit_date":           [d.date() for d in submit_dates],
        "review_start_date":     [d.date() for d in review_start_dates],
        "review_end_date":       [d.date() for d in review_end_dates],
        "committee_date":        [d.date() for d in committee_dates],
        "publish_date":          [d.date() for d in publish_dates],
        "analyst_id":            analysts,
        "asset_class":           ac,
        "region":                reg,
        "complexity":            comp,
        "rating_action":         ra,
        "sla_days":              sla.astype(int),
        "stage_queue_days":      stage_queue_days.round(2),
        "stage_review_days":     stage_review_days.round(2),
        "stage_committee_days":  stage_committee_days.round(2),
        "stage_publish_days":    stage_publish_days.round(2),
        "cycle_time_days":       cycle_time.round(2),
        "sla_breach":            sla_breach,
        "concurrent_cases":      concurrent,
        "quarter":               quarters,
    })

    df = df.sort_values("submit_date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    cfg = RatingOpsConfig(n_cases=500, seed=0)
    df = generate_rating_ops_data(cfg)
    print(df.head(5).to_string())
    print(f"\nRows: {len(df)}")
    print(f"SLA breach rate: {df['sla_breach'].mean():.1%}")
    print(f"Median cycle time: {df['cycle_time_days'].median():.1f} days")
