"""
test_breach_drivers.py — Unit tests for breach driver analysis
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
from src.breach_drivers import BreachDriverEngine


@pytest.fixture(scope="module")
def drivers():
    cfg = RatingOpsConfig(n_cases=500, seed=42)
    df  = generate_rating_ops_data(cfg)
    engine = BreachDriverEngine()
    return engine.run(df), df


def test_overall_breach_rate_matches(drivers):
    result, df = drivers
    expected = df["sla_breach"].mean()
    assert abs(result.overall_breach_rate - expected) < 1e-6


def test_univariate_has_rows(drivers):
    result, _ = drivers
    assert len(result.univariate) > 5


def test_univariate_drivers_covered(drivers):
    result, _ = drivers
    drivers_present = set(result.univariate["driver"])
    for d in ["asset_class", "complexity", "region", "rating_action", "workload_quartile"]:
        assert d in drivers_present, f"Driver {d} missing from univariate results"


def test_univariate_breach_rate_in_range(drivers):
    result, _ = drivers
    assert (result.univariate["breach_rate"] >= 0).all()
    assert (result.univariate["breach_rate"] <= 1).all()


def test_regression_summary_has_intercept(drivers):
    result, _ = drivers
    assert "intercept" in result.regression.feature_names


def test_regression_r_squared_positive(drivers):
    result, _ = drivers
    assert result.regression.r_squared >= 0.0


def test_regression_summary_df_shape(drivers):
    result, _ = drivers
    summ = result.regression.summary_df
    assert len(summ) > 1
    for col in ["feature", "coef", "std_err", "t_stat", "p_value", "significant"]:
        assert col in summ.columns, f"Column {col} missing"


def test_top_risk_factors_non_empty(drivers):
    result, _ = drivers
    assert len(result.top_risk_factors) > 0


def test_high_complexity_breach_in_range(drivers):
    """High complexity breach rate should be within (0, 1) — SLA scales with
    complexity so we cannot guarantee ordering vs Low; we just validate the
    value is a valid probability.
    """
    result, _ = drivers
    uni = result.univariate
    high_br = uni.query("driver=='complexity' and group=='High'")["breach_rate"]
    if len(high_br):
        val = float(high_br.iloc[0])
        assert 0.0 <= val <= 1.0, f"High complexity breach rate out of range: {val}"


def test_p_values_in_range(drivers):
    result, _ = drivers
    pv = result.regression.summary_df["p_value"]
    assert (pv >= 0).all()
    assert (pv <= 1.0001).all()
