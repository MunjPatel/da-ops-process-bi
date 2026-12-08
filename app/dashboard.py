"""
dashboard.py — Rating-Ops Process BI: Streamlit Ops Scorecard
==============================================================
Run from project root:
    streamlit run app/dashboard.py

Tabs
----
  1. Overview KPIs     — headline metrics + cycle-time distribution
  2. Segment Drilldown — breach rate by asset class / complexity / region
  3. Backlog Monitor   — open-case trend over time
  4. Breach Drivers    — regression + univariate root-cause panel
  5. Analyst Leaderboard — per-analyst performance table
"""

from __future__ import annotations

import os
import sys

# ── Path setup ───────────────────────────────────────────────────────────────
_APP_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.dirname(_APP_DIR)
PROJECTS_ROOT = os.path.dirname(os.path.dirname(PROJECT_ROOT))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, PROJECTS_ROOT)

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.data_generator import RatingOpsConfig, generate_rating_ops_data
from src.kpi_engine import KpiEngine
from src.breach_drivers import BreachDriverEngine

try:
    from shared.plot_theme import COLORS, apply_plotly_theme
except ImportError:
    COLORS = {
        "bg": "#0f1419", "panel": "#1a2332", "text": "#e7ecf3",
        "muted": "#8b9bb4", "accent": "#2dd4bf", "accent2": "#38bdf8",
        "warn": "#f59e0b", "danger": "#f87171", "good": "#34d399",
        "grid": "#243044",
    }
    def apply_plotly_theme(fig):
        fig.update_layout(
            paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["panel"],
            font=dict(color=COLORS["text"]),
        )
        return fig


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Rating-Ops BI | Ops Scorecard",
    page_icon="📊",
    layout="wide",
)

# Dark CSS
st.markdown(
    f"""
    <style>
    html, body, [data-testid="stAppViewContainer"] {{
        background-color: {COLORS["bg"]}; color: {COLORS["text"]};
    }}
    [data-testid="metric-container"] {{
        background: {COLORS["panel"]}; border-radius: 8px; padding: 12px;
        border: 1px solid {COLORS["grid"]};
    }}
    .stTabs [data-baseweb="tab"] {{
        color: {COLORS["muted"]};
    }}
    .stTabs [data-baseweb="tab"][aria-selected="true"] {{
        color: {COLORS["accent"]};
        border-bottom: 2px solid {COLORS["accent"]};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data loading (cached) ────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading rating-ops data…")
def load_data(n_cases: int = 2_000, seed: int = 42):
    cfg = RatingOpsConfig(n_cases=n_cases, seed=seed)
    df  = generate_rating_ops_data(cfg)
    kpi = KpiEngine().run(df)
    drv = BreachDriverEngine().run(df)
    return df, kpi, drv


# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    n_cases = st.slider("Dataset size (cases)", 500, 5_000, 2_000, step=500)
    seed    = st.number_input("Random seed", value=42, step=1)
    asset_filter = st.multiselect(
        "Asset Class filter",
        ["Corporate", "Structured Finance", "Financial Institution", "Sovereign", "Municipal"],
        default=["Corporate", "Structured Finance", "Financial Institution", "Sovereign", "Municipal"],
    )
    complexity_filter = st.multiselect(
        "Complexity filter", ["Low", "Medium", "High"], default=["Low", "Medium", "High"]
    )
    st.markdown("---")
    st.markdown(
        "**Rating-Ops BI**  \nMoody's-Analogue Scorecard  \n"
        "_Portfolio project · Dec 2026_"
    )

df_full, kpi_full, drv_full = load_data(n_cases, seed)

# Apply filters
mask = (
    df_full["asset_class"].isin(asset_filter) &
    df_full["complexity"].isin(complexity_filter)
)
df  = df_full[mask].copy()

# Recompute KPIs on filtered data
kpi = KpiEngine().run(df) if len(df) > 10 else kpi_full
drv = BreachDriverEngine().run(df) if len(df) > 10 else drv_full

o   = kpi.overall


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    f"<h1 style='color:{COLORS['accent']};margin-bottom:4px'>📊 Rating-Ops Process BI</h1>"
    f"<p style='color:{COLORS['muted']};font-size:14px'>Credit-Rating Production Scorecard "
    f"| {o['total_cases']:,} cases | Moody's-Analogue Pipeline</p>",
    unsafe_allow_html=True,
)

# ── Headline KPIs ────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric("Total Cases", f"{o['total_cases']:,}")
with c2:
    st.metric("Median Cycle Time", f"{o['median_cycle_time']:.1f}d")
with c3:
    br_pct = o["sla_breach_rate"] * 100
    st.metric("SLA Breach Rate", f"{br_pct:.1f}%",
              delta=f"{o['n_breaches']:,} breaches",
              delta_color="inverse")
with c4:
    st.metric("P25 / P75 Cycle", f"{o['p25_cycle_time']:.0f}d / {o['p75_cycle_time']:.0f}d")
with c5:
    st.metric("Avg Concurrent Cases", f"{o['mean_concurrent_cases']:.1f}")

st.markdown("---")


# ── Tabs ─────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📈 Overview",
    "🔍 Segment Drilldown",
    "📋 Backlog Monitor",
    "🔬 Breach Drivers",
    "👩‍💼 Analyst Board",
])


# ── Tab 1: Overview ──────────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Cycle-Time Distribution")
    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df["cycle_time_days"], nbinsx=40,
            marker_color=COLORS["accent"], opacity=0.8, name="Cycle Time",
        ))
        med = o["median_cycle_time"]
        avg_sla = df["sla_days"].mean()
        fig.add_vline(x=med, line_dash="dash", line_color=COLORS["warn"],
                      annotation_text=f"Median {med:.0f}d", annotation_font_color=COLORS["warn"])
        fig.add_vline(x=avg_sla, line_dash="dot", line_color=COLORS["danger"],
                      annotation_text=f"Avg SLA {avg_sla:.0f}d",
                      annotation_font_color=COLORS["danger"])
        fig.update_layout(title="Overall Cycle Time (days)", xaxis_title="Days", yaxis_title="Cases")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        for comp, clr in [("Low", COLORS["good"]), ("Medium", COLORS["accent"]), ("High", COLORS["danger"])]:
            sub = df[df["complexity"] == comp]["cycle_time_days"]
            if len(sub):
                fig2.add_trace(go.Box(y=sub, name=comp, marker_color=clr, boxmean=True))
        fig2.update_layout(title="Cycle Time by Complexity",
                           yaxis_title="Days", showlegend=True)
        apply_plotly_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Pipeline Stage Breakdown")
    sb = kpi.stage_breakdown
    fig3 = go.Figure(go.Bar(
        x=sb["stage"], y=sb["mean_days"],
        text=sb["mean_days"].apply(lambda x: f"{x:.1f}d"),
        textposition="outside",
        marker_color=[COLORS["accent2"], COLORS["accent"], COLORS["warn"], COLORS["muted"]],
    ))
    fig3.update_layout(title="Average Days per Pipeline Stage",
                       xaxis_title="Stage", yaxis_title="Mean Days")
    apply_plotly_theme(fig3)
    st.plotly_chart(fig3, use_container_width=True)


# ── Tab 2: Segment Drilldown ─────────────────────────────────────────────────
with tabs[1]:
    seg_choice = st.radio(
        "Group by",
        ["Asset Class", "Region", "Complexity", "Rating Action", "Quarter"],
        horizontal=True,
    )
    seg_map = {
        "Asset Class":   kpi.by_asset_class,
        "Region":        kpi.by_region,
        "Complexity":    kpi.by_complexity,
        "Rating Action": kpi.by_rating_action,
        "Quarter":       kpi.by_quarter,
    }
    seg_df = seg_map[seg_choice].sort_values("sla_breach_rate", ascending=False)
    overall_br = o["sla_breach_rate"]

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Bar(
            x=seg_df["sla_breach_rate"] * 100,
            y=seg_df["segment_value"],
            orientation="h",
            marker_color=[COLORS["danger"] if r > overall_br else COLORS["good"]
                          for r in seg_df["sla_breach_rate"]],
            text=seg_df["sla_breach_rate"].apply(lambda x: f"{x:.1%}"),
            textposition="outside",
        ))
        fig.add_vline(x=overall_br * 100, line_dash="dash", line_color=COLORS["warn"],
                      annotation_text="Overall", annotation_font_color=COLORS["warn"])
        fig.update_layout(title=f"SLA Breach Rate by {seg_choice}",
                          xaxis_title="Breach Rate (%)", xaxis_ticksuffix="%")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="Median",
            x=seg_df["segment_value"],
            y=seg_df["median_cycle_time"],
            marker_color=COLORS["accent"],
        ))
        fig2.add_trace(go.Scatter(
            name="P75",
            x=seg_df["segment_value"],
            y=seg_df["p75_cycle_time"],
            mode="markers",
            marker=dict(color=COLORS["warn"], size=8, symbol="diamond"),
        ))
        fig2.update_layout(title=f"Cycle Time by {seg_choice}",
                           xaxis_title=seg_choice, yaxis_title="Days",
                           barmode="group")
        apply_plotly_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Detailed KPI Table")
    display_cols = ["segment_value", "n_cases", "median_cycle_time", "sla_breach_rate",
                    "n_breaches", "mean_queue_days", "mean_review_days"]
    st.dataframe(
        seg_df[display_cols].rename(columns={
            "segment_value": seg_choice,
            "median_cycle_time": "Median Cycle (d)",
            "sla_breach_rate": "Breach Rate",
            "n_breaches": "# Breaches",
            "mean_queue_days": "Queue (d)",
            "mean_review_days": "Review (d)",
        }).style.format({
            "Median Cycle (d)": "{:.1f}",
            "Breach Rate": "{:.1%}",
            "Queue (d)": "{:.1f}",
            "Review (d)": "{:.1f}",
        }),
        use_container_width=True,
    )


# ── Tab 3: Backlog Monitor ───────────────────────────────────────────────────
with tabs[2]:
    bt = kpi.backlog_timeseries
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bt["month"], y=bt["backlog_total"],
        fill="tozeroy", fillcolor=f"rgba(45,212,191,0.15)",
        line=dict(color=COLORS["accent"], width=2),
        name="Backlog (open cases)",
    ))
    fig.add_trace(go.Scatter(
        x=bt["month"], y=bt["breach_in_backlog"],
        line=dict(color=COLORS["danger"], width=1.5, dash="dash"),
        name="Breach cases in backlog",
    ))
    fig.update_layout(
        title="Monthly Backlog: Open Cases Over Time",
        xaxis_title="Month", yaxis_title="Open Cases",
        legend=dict(x=0.01, y=0.99),
    )
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Quarterly Throughput")
    tput = kpi.throughput
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=tput["quarter"], y=tput["submitted"],
        name="Submitted", marker_color=COLORS["accent2"],
    ))
    fig2.add_trace(go.Bar(
        x=tput["quarter"], y=tput["completed"],
        name="Completed (published)", marker_color=COLORS["good"],
    ))
    fig2.update_layout(title="Submissions vs. Completions per Quarter",
                       xaxis_title="Quarter", yaxis_title="Cases",
                       barmode="group")
    apply_plotly_theme(fig2)
    st.plotly_chart(fig2, use_container_width=True)


# ── Tab 4: Breach Drivers ────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Univariate Breach Rate by Driver")
    uni = drv.univariate.sort_values("vs_baseline_ppt", ascending=False)
    overall_br_pct = drv.overall_breach_rate * 100

    driver_choice = st.selectbox(
        "Driver",
        ["asset_class", "complexity", "region", "rating_action", "workload_quartile"],
    )
    sub_uni = uni[uni["driver"] == driver_choice].sort_values("breach_rate", ascending=True)
    fig = go.Figure(go.Bar(
        x=sub_uni["breach_rate"] * 100,
        y=sub_uni["group"],
        orientation="h",
        marker_color=[COLORS["danger"] if v > 0 else COLORS["good"]
                      for v in sub_uni["vs_baseline_ppt"]],
        text=sub_uni["breach_rate"].apply(lambda x: f"{x:.1%}"),
        textposition="outside",
    ))
    fig.add_vline(x=overall_br_pct, line_dash="dash", line_color=COLORS["warn"],
                  annotation_text=f"Baseline {overall_br_pct:.1f}%",
                  annotation_font_color=COLORS["warn"])
    fig.update_layout(title=f"Breach Rate by {driver_choice.replace('_', ' ').title()}",
                      xaxis_title="Breach Rate (%)", xaxis_ticksuffix="%")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Linear Probability Model — Regression Coefficients")
    st.markdown(
        f"**LPM R² = {drv.regression.r_squared:.3f}**  "
        f"— coefficient = marginal P(breach) change (all else equal)"
    )
    reg_df = drv.regression.summary_df.copy()
    reg_df = reg_df[reg_df["feature"] != "intercept"].sort_values("coef", ascending=True)
    reg_df["label"] = (
        reg_df["feature"]
        .str.replace("asset_class_", "AC: ", regex=False)
        .str.replace("complexity_", "Cx: ", regex=False)
        .str.replace("region_", "Reg: ", regex=False)
        .str.replace("rating_action_", "RA: ", regex=False)
        .str.replace("workload_quartile_", "WL: ", regex=False)
        .str.replace("workload_z", "Workload(z)", regex=False)
    )
    ci = 1.96 * reg_df["std_err"]
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=reg_df["coef"] * 100,
        y=reg_df["label"],
        orientation="h",
        error_x=dict(array=(ci * 100).tolist(), color=COLORS["muted"], thickness=1),
        marker_color=[COLORS["danger"] if s else COLORS["muted"]
                      for s in reg_df["significant"]],
        name="Coefficient (pp)",
    ))
    fig2.add_vline(x=0, line_color=COLORS["warn"], line_dash="dash")
    fig2.update_layout(
        title="Regression Coefficients (red = significant at 5%)",
        xaxis_title="Marginal P(Breach) (%)", xaxis_ticksuffix="%",
        height=max(400, len(reg_df) * 22),
    )
    apply_plotly_theme(fig2)
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Full regression table"):
        st.dataframe(
            reg_df[["label", "coef", "std_err", "t_stat", "p_value", "significant"]]
            .rename(columns={"label": "Feature"})
            .style.format({"coef": "{:.4f}", "std_err": "{:.4f}",
                           "t_stat": "{:.2f}", "p_value": "{:.4f}"}),
            use_container_width=True,
        )


# ── Tab 5: Analyst Leaderboard ───────────────────────────────────────────────
with tabs[4]:
    st.subheader("Analyst Performance Scorecard")
    ana = kpi.by_analyst.sort_values("sla_breach_rate", ascending=False)

    fig = px.scatter(
        ana,
        x="median_cycle_time",
        y="sla_breach_rate",
        size="n_cases",
        text="segment_value",
        color="sla_breach_rate",
        color_continuous_scale=["#34d399", "#f59e0b", "#f87171"],
        labels={
            "median_cycle_time": "Median Cycle Time (days)",
            "sla_breach_rate":   "SLA Breach Rate",
            "n_cases":           "# Cases",
            "segment_value":     "Analyst",
        },
        title="Analyst: Cycle Time vs SLA Breach Rate (bubble = case load)",
    )
    fig.update_traces(textposition="top center", textfont=dict(color=COLORS["text"], size=8))
    fig.update_layout(yaxis_tickformat=".0%")
    apply_plotly_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Full Analyst Table")
    display_ana = ana[["segment_value", "n_cases", "median_cycle_time",
                        "sla_breach_rate", "n_breaches", "mean_concurrent"]].rename(columns={
        "segment_value":    "Analyst",
        "n_cases":          "Cases",
        "median_cycle_time":"Median Cycle (d)",
        "sla_breach_rate":  "Breach Rate",
        "n_breaches":       "# Breaches",
        "mean_concurrent":  "Avg Concurrent",
    })
    st.dataframe(
        display_ana.style.format({
            "Median Cycle (d)": "{:.1f}",
            "Breach Rate": "{:.1%}",
            "Avg Concurrent": "{:.1f}",
        }).background_gradient(subset=["Breach Rate"], cmap="RdYlGn_r"),
        use_container_width=True,
    )
