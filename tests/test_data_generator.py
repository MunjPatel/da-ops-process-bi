"""
test_data_generator.py — Unit tests for synthetic data generator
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


@pytest.fixture(scope="module")
def small_df():
    cfg = RatingOpsConfig(n_cases=300, seed=0)
    return generate_rating_ops_data(cfg)


def test_row_count(small_df):
    assert len(small_df) == 300


def test_required_columns(small_df):
    required = [
        "case_id", "submit_date", "review_start_date", "review_end_date",
        "committee_date", "publish_date", "analyst_id", "asset_class",
        "region", "complexity", "rating_action", "sla_days",
        "stage_queue_days", "stage_review_days", "stage_committee_days",
        "stage_publish_days", "cycle_time_days", "sla_breach",
        "concurrent_cases", "quarter",
    ]
    for col in required:
        assert col in small_df.columns, f"Missing column: {col}"


def test_no_nulls_in_key_columns(small_df):
    key_cols = ["case_id", "cycle_time_days", "sla_breach",
                "asset_class", "analyst_id", "complexity"]
    null_counts = small_df[key_cols].isnull().sum()
    assert null_counts.sum() == 0, f"Nulls found: {null_counts[null_counts > 0]}"


def test_cycle_time_positive(small_df):
    assert (small_df["cycle_time_days"] > 0).all()


def test_cycle_time_cap(small_df):
    # Capped at 180 days
    assert (small_df["cycle_time_days"] <= 180).all()


def test_sla_breach_binary(small_df):
    assert set(small_df["sla_breach"].unique()).issubset({0, 1})


def test_sla_breach_consistent(small_df):
    """Cases where cycle_time > sla_days must have sla_breach == 1."""
    over_sla = small_df["cycle_time_days"] > small_df["sla_days"]
    assert (small_df.loc[over_sla, "sla_breach"] == 1).all()


def test_stage_sum_equals_cycle(small_df):
    """Stage days must sum to total cycle time (within floating-point tolerance)."""
    stage_sum = (
        small_df["stage_queue_days"] +
        small_df["stage_review_days"] +
        small_df["stage_committee_days"] +
        small_df["stage_publish_days"]
    )
    diff = (stage_sum - small_df["cycle_time_days"]).abs()
    assert diff.max() < 1.0, f"Max stage-sum discrepancy: {diff.max():.4f}"


def test_asset_class_values(small_df):
    expected = {"Corporate", "Structured Finance", "Financial Institution",
                "Sovereign", "Municipal"}
    assert set(small_df["asset_class"].unique()).issubset(expected)


def test_complexity_values(small_df):
    assert set(small_df["complexity"].unique()).issubset({"Low", "Medium", "High"})


def test_region_values(small_df):
    assert set(small_df["region"].unique()).issubset({"Americas", "EMEA", "APAC"})


def test_sla_days_positive(small_df):
    assert (small_df["sla_days"] > 0).all()


def test_concurrent_cases_non_negative(small_df):
    assert (small_df["concurrent_cases"] >= 0).all()


def test_reproducibility():
    df1 = generate_rating_ops_data(RatingOpsConfig(n_cases=100, seed=7))
    df2 = generate_rating_ops_data(RatingOpsConfig(n_cases=100, seed=7))
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seeds_differ():
    df1 = generate_rating_ops_data(RatingOpsConfig(n_cases=100, seed=1))
    df2 = generate_rating_ops_data(RatingOpsConfig(n_cases=100, seed=2))
    assert not df1["cycle_time_days"].equals(df2["cycle_time_days"])
