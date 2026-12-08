"""
kpi_engine.py — Ops KPI Calculator
====================================
Computes the core scorecard KPIs from the rating-ops case DataFrame:

  1. Median cycle time (overall + by segment)
  2. SLA breach rate  (overall + by segment)
  3. Backlog snapshot (cases open at any reference date)
  4. Stage-level breakdown (queue / review / committee / publish)
  5. Throughput trend (submissions + completions by quarter)

All results are returned as simple DataFrames / scalars for easy
consumption by run_mvp.py and the Streamlit dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
import numpy as np
from typing import Union


# ── Helper ───────────────────────────────────────────────────────────────────

SEGMENT_COLS = ["asset_class", "region", "complexity", "rating_action", "analyst_id", "quarter"]


def _agg_kpi(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Return KPI summary aggregated by a single grouping column."""
    grp = df.groupby(group_col, observed=True)
    agg = grp.agg(
        n_cases=("case_id", "count"),
        median_cycle_time=("cycle_time_days", "median"),
        p25_cycle_time=("cycle_time_days", lambda x: x.quantile(0.25)),
        p75_cycle_time=("cycle_time_days", lambda x: x.quantile(0.75)),
        mean_cycle_time=("cycle_time_days", "mean"),
        sla_breach_rate=("sla_breach", "mean"),
        n_breaches=("sla_breach", "sum"),
        mean_concurrent=("concurrent_cases", "mean"),
        mean_queue_days=("stage_queue_days", "mean"),
        mean_review_days=("stage_review_days", "mean"),
        mean_committee_days=("stage_committee_days", "mean"),
        mean_publish_days=("stage_publish_days", "mean"),
    ).reset_index()
    agg["segment_col"] = group_col
    agg = agg.rename(columns={group_col: "segment_value"})
    agg["segment_value"] = agg["segment_value"].astype(str)
    return agg.round(2)


# ── Main result container ────────────────────────────────────────────────────

@dataclass
class KpiResults:
    overall: dict                   # single-row summary dict
    by_asset_class: pd.DataFrame
    by_region: pd.DataFrame
    by_complexity: pd.DataFrame
    by_rating_action: pd.DataFrame
    by_analyst: pd.DataFrame
    by_quarter: pd.DataFrame
    all_segments: pd.DataFrame      # stacked long-form of all segments
    stage_breakdown: pd.DataFrame   # mean stage times overall
    backlog_timeseries: pd.DataFrame  # monthly backlog snapshot
    throughput: pd.DataFrame        # quarterly submit + publish counts


# ── Calculator ───────────────────────────────────────────────────────────────

class KpiEngine:
    """Compute all ops KPIs from the cases DataFrame."""

    def run(self, df: pd.DataFrame) -> KpiResults:
        # ── Overall summary ─────────────────────────────────────────────────
        overall = {
            "total_cases":           int(len(df)),
            "median_cycle_time":     float(df["cycle_time_days"].median()),
            "mean_cycle_time":       float(df["cycle_time_days"].mean()),
            "p25_cycle_time":        float(df["cycle_time_days"].quantile(0.25)),
            "p75_cycle_time":        float(df["cycle_time_days"].quantile(0.75)),
            "sla_breach_rate":       float(df["sla_breach"].mean()),
            "n_breaches":            int(df["sla_breach"].sum()),
            "mean_queue_days":       float(df["stage_queue_days"].mean()),
            "mean_review_days":      float(df["stage_review_days"].mean()),
            "mean_committee_days":   float(df["stage_committee_days"].mean()),
            "mean_publish_days":     float(df["stage_publish_days"].mean()),
            "mean_concurrent_cases": float(df["concurrent_cases"].mean()),
        }

        # ── Segment KPIs ────────────────────────────────────────────────────
        by_ac   = _agg_kpi(df, "asset_class")
        by_reg  = _agg_kpi(df, "region")
        by_comp = _agg_kpi(df, "complexity")
        by_ra   = _agg_kpi(df, "rating_action")
        by_ana  = _agg_kpi(df, "analyst_id")
        by_q    = _agg_kpi(df, "quarter")

        all_seg = pd.concat([by_ac, by_reg, by_comp, by_ra, by_q], ignore_index=True)

        # ── Stage breakdown ──────────────────────────────────────────────────
        stage_cols = ["stage_queue_days", "stage_review_days",
                      "stage_committee_days", "stage_publish_days"]
        stage_means = df[stage_cols].mean()
        stage_pct   = stage_means / stage_means.sum() * 100

        stage_breakdown = pd.DataFrame({
            "stage":       ["Queue", "Review", "Committee", "Publish"],
            "mean_days":   stage_means.values.round(2),
            "pct_of_cycle": stage_pct.values.round(1),
        })

        # ── Monthly backlog ──────────────────────────────────────────────────
        backlog_ts = self._compute_backlog(df)

        # ── Quarterly throughput ─────────────────────────────────────────────
        throughput = self._compute_throughput(df)

        return KpiResults(
            overall=overall,
            by_asset_class=by_ac,
            by_region=by_reg,
            by_complexity=by_comp,
            by_rating_action=by_ra,
            by_analyst=by_ana,
            by_quarter=by_q,
            all_segments=all_seg,
            stage_breakdown=stage_breakdown,
            backlog_timeseries=backlog_ts,
            throughput=throughput,
        )

    # ── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _compute_backlog(df: pd.DataFrame) -> pd.DataFrame:
        """
        Backlog = number of cases where submit_date <= ref_date < publish_date.
        Computed at first day of each month in the data window.
        """
        df = df.copy()
        df["submit_date"]  = pd.to_datetime(df["submit_date"])
        df["publish_date"] = pd.to_datetime(df["publish_date"])

        min_dt = df["submit_date"].min()
        max_dt = df["publish_date"].max()
        months = pd.date_range(min_dt.replace(day=1), max_dt.replace(day=1), freq="MS")

        rows = []
        for ref in months:
            open_mask = (df["submit_date"] <= ref) & (df["publish_date"] > ref)
            backlog_total = int(open_mask.sum())

            # backlog by asset class
            if backlog_total > 0:
                sub = df[open_mask]
                by_ac = sub["asset_class"].value_counts()
            else:
                by_ac = pd.Series(dtype=int)

            rows.append({
                "month":          ref,
                "backlog_total":  backlog_total,
                "breach_in_backlog": int(df[open_mask]["sla_breach"].sum()),
            })

        return pd.DataFrame(rows)

    @staticmethod
    def _compute_throughput(df: pd.DataFrame) -> pd.DataFrame:
        """Cases submitted and published per quarter."""
        df = df.copy()
        df["submit_date"]  = pd.to_datetime(df["submit_date"])
        df["publish_date"] = pd.to_datetime(df["publish_date"])

        submitted  = df.groupby("quarter").size().rename("submitted")
        completed  = df.groupby(
            df["publish_date"].dt.to_period("Q").astype(str)
        ).size().rename("completed")

        tput = pd.concat([submitted, completed], axis=1).fillna(0).astype(int)
        tput.index.name = "quarter"
        return tput.reset_index()
