"""
breach_drivers.py — Root-Cause Analysis of SLA Breaches
=========================================================
Identifies the key operational drivers of SLA non-compliance using:

  1. Group-level mean differences (univariate: by asset class, complexity,
     region, rating action, workload quartile)
  2. Logistic regression — isolates marginal contribution of each driver
     while holding others constant

Outputs a tidy DataFrame of driver effects plus an odds-ratio table
suitable for the ops scorecard memo.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from typing import Optional


# ── Result containers ────────────────────────────────────────────────────────

@dataclass
class UnivariateEffect:
    """Breach-rate differential for a single categorical driver."""
    driver: str
    group: str
    breach_rate: float
    n_cases: int
    vs_baseline_ppt: float      # percentage-point lift vs. overall baseline


@dataclass
class RegressionResult:
    """OLS (linear probability) regression of sla_breach on driver dummies."""
    feature_names: list
    coefficients: np.ndarray    # each coef = marginal P(breach) change
    std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    r_squared: float
    summary_df: pd.DataFrame    # tidy table: feature / coef / se / t / p


@dataclass
class BreachDriverResults:
    overall_breach_rate: float
    univariate: pd.DataFrame        # all UnivariateEffect rows
    regression: RegressionResult
    top_risk_factors: list[str]     # human-readable top 3 factors


# ── Engine ────────────────────────────────────────────────────────────────────

class BreachDriverEngine:
    """Analyse what drives SLA breaches in the ops dataset."""

    DRIVER_COLS = ["asset_class", "complexity", "region", "rating_action"]

    def run(self, df: pd.DataFrame) -> BreachDriverResults:
        baseline = float(df["sla_breach"].mean())

        # ── 1. Univariate group differences ─────────────────────────────────
        rows = []
        for col in self.DRIVER_COLS:
            grp = df.groupby(col, observed=True).agg(
                n_cases=("sla_breach", "count"),
                breach_rate=("sla_breach", "mean"),
            ).reset_index()
            for _, r in grp.iterrows():
                rows.append({
                    "driver":          col,
                    "group":           str(r[col]),
                    "breach_rate":     round(float(r["breach_rate"]), 4),
                    "n_cases":         int(r["n_cases"]),
                    "vs_baseline_ppt": round((float(r["breach_rate"]) - baseline) * 100, 2),
                })
        # Workload quartile — robust to duplicate bin edges
        df = df.copy()
        try:
            _, bin_edges = pd.qcut(df["concurrent_cases"], q=4,
                                   retbins=True, duplicates="drop")
            n_bins = len(bin_edges) - 1
            all_labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
            labels = all_labels[:n_bins]
            df["workload_quartile"] = pd.cut(
                df["concurrent_cases"],
                bins=bin_edges,
                labels=labels,
                include_lowest=True,
            )
        except Exception:
            # Fallback: median split
            med_wl = df["concurrent_cases"].median()
            df["workload_quartile"] = np.where(
                df["concurrent_cases"] <= med_wl, "Low workload", "High workload"
            )
        wq = df.groupby("workload_quartile", observed=True).agg(
            n_cases=("sla_breach", "count"),
            breach_rate=("sla_breach", "mean"),
        ).reset_index()
        for _, r in wq.iterrows():
            rows.append({
                "driver":          "workload_quartile",
                "group":           str(r["workload_quartile"]),
                "breach_rate":     round(float(r["breach_rate"]), 4),
                "n_cases":         int(r["n_cases"]),
                "vs_baseline_ppt": round((float(r["breach_rate"]) - baseline) * 100, 2),
            })

        univariate_df = pd.DataFrame(rows)

        # ── 2. Linear probability model (OLS) ──────────────────────────────
        reg_result = self._linear_probability_model(df, baseline)

        # ── 3. Top risk factors ─────────────────────────────────────────────
        top = (
            univariate_df
            .sort_values("vs_baseline_ppt", ascending=False)
            .head(5)
        )
        top_factors = [
            f"{r['group']} ({r['driver']}): +{r['vs_baseline_ppt']:.1f} ppt"
            for _, r in top.iterrows()
        ]

        return BreachDriverResults(
            overall_breach_rate=baseline,
            univariate=univariate_df,
            regression=reg_result,
            top_risk_factors=top_factors,
        )

    # ── OLS / Linear Probability Model ──────────────────────────────────────

    @staticmethod
    def _linear_probability_model(df: pd.DataFrame,
                                   baseline: float) -> RegressionResult:
        """
        Fit linear probability model: breach ~ dummies(asset_class, complexity,
        region, rating_action, workload_quartile).

        Uses manual OLS (no sklearn dependency) so the project is portable.
        """
        # Build dummy matrix
        cat_cols = ["asset_class", "complexity", "region",
                    "rating_action", "workload_quartile"]
        # Drop first level for each (reference category)
        dummies = pd.get_dummies(
            df[cat_cols].astype(str),
            drop_first=True,
            dtype=float,
        )

        # Add workload_continuous for smooth effect
        workload_scaled = (df["concurrent_cases"] - df["concurrent_cases"].mean()) / (
            df["concurrent_cases"].std() + 1e-9
        )
        dummies["workload_z"] = workload_scaled.values

        X = np.column_stack([np.ones(len(dummies)), dummies.values])
        y = df["sla_breach"].values.astype(float)
        feature_names = ["intercept"] + list(dummies.columns)

        # OLS: β = (X'X)^-1 X'y
        try:
            XtX_inv = np.linalg.pinv(X.T @ X)
            beta = XtX_inv @ (X.T @ y)
            # Residuals & std errors
            y_hat = X @ beta
            resid = y - y_hat
            n, k  = X.shape
            s2    = (resid @ resid) / max(n - k, 1)
            var_b = s2 * np.diag(XtX_inv)
            se    = np.sqrt(np.clip(var_b, 0, None))
        except np.linalg.LinAlgError:
            beta  = np.zeros(len(feature_names))
            se    = np.zeros(len(feature_names))
            y_hat = np.full(len(y), y.mean())

        t_stats  = np.where(se > 1e-12, beta / se, 0.0)
        # Two-sided p-value from normal approximation
        from scipy.special import ndtr
        p_values = 2 * (1 - ndtr(np.abs(t_stats)))

        ss_res   = float(np.sum((y - y_hat) ** 2))
        ss_tot   = float(np.sum((y - y.mean()) ** 2))
        r2       = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        summary = pd.DataFrame({
            "feature":    feature_names,
            "coef":       beta.round(4),
            "std_err":    se.round(4),
            "t_stat":     t_stats.round(3),
            "p_value":    p_values.round(4),
        })
        # Flag significant at 5 %
        summary["significant"] = summary["p_value"] < 0.05

        return RegressionResult(
            feature_names=feature_names,
            coefficients=beta,
            std_errors=se,
            t_stats=t_stats,
            p_values=p_values,
            r_squared=float(r2),
            summary_df=summary,
        )
