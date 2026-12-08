"""
test_kpi_engine.py — Unit tests for KPI engine
"""

import sys
import os

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECTS_ROOT = os.path.dirname(os.path.dirname(PROJECT_ROOT))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECTS_ROOT)

import pandas as pd
import numpy as np
import pytest

from src.data_generator import RatingOpsConfig, generate_rating_ops_data
from src.kpi_engine import KpiEngine


@pytest.fixture(scope="module")
def kpi():
    cfg = RatingOpsConfig(n_cases=400, seed=42)
    df  = generate_rating_ops_data(cfg)
    engine = KpiEngine()
    return engine.run(df), df


def test_overall_breach_rate_in_range(kpi):
    result, _ = kpi
    # Expect 10–70 % breach rate for synthetic data
    br = result.overall["sla_breach_rate"]
    assert 0.05 <= br <= 0.90, f"Unexpected breach rate: {br:.2%}"


def test_overall_median_positive(kpi):
    result, _ = kpi
    assert result.overall["median_cycle_time"] > 0


def test_total_cases_matches(kpi):
    result, df = kpi
    assert result.overall["total_cases"] == len(df)


def test_n_breaches_matches(kpi):
    result, df = kpi
    assert result.overall["n_breaches"] == int(df["sla_breach"].sum())


def test_by_asset_class_covers_all(kpi):
    result, df = kpi
    expected = set(df["asset_class"].unique())
    got      = set(result.by_asset_class["segment_value"])
    assert expected == got


def test_by_region_covers_all(kpi):
    result, df = kpi
    expected = set(df["region"].unique())
    got      = set(result.by_region["segment_value"])
    assert expected == got


def test_stage_breakdown_sums_to_100(kpi):
    result, _ = kpi
    total_pct = result.stage_breakdown["pct_of_cycle"].sum()
    assert abs(total_pct - 100.0) < 0.5, f"Stage pcts sum to {total_pct:.1f}"


def test_stage_breakdown_has_four_stages(kpi):
    result, _ = kpi
    assert len(result.stage_breakdown) == 4


def test_backlog_non_negative(kpi):
    result, _ = kpi
    assert (result.backlog_timeseries["backlog_total"] >= 0).all()


def test_throughput_has_quarters(kpi):
    result, _ = kpi
    assert len(result.throughput) > 0


def test_all_segments_has_rows(kpi):
    result, _ = kpi
    assert len(result.all_segments) > 10


def test_complexity_cycle_time_order(kpi):
    """High complexity cases must have longer median cycle time than Low,
    since the complexity multiplier scales both cycle time and SLA;
    absolute cycle time (not breach rate) is the discriminator here.
    """
    result, _ = kpi
    cp = result.by_complexity.set_index("segment_value")
    if "Low" in cp.index and "High" in cp.index:
        assert cp.loc["High", "median_cycle_time"] >= cp.loc["Low", "median_cycle_time"], (
            "Expected High complexity to have longer median cycle time than Low"
        )


def test_analyst_kpi_all_analysts_present(kpi):
    result, df = kpi
    analyst_in_data = set(df["analyst_id"].unique())
    analyst_in_kpi  = set(result.by_analyst["segment_value"])
    assert analyst_in_data == analyst_in_kpi
