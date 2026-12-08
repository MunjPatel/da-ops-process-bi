"""
visualize.py — Plot Generation for Rating-Ops BI
==================================================
Produces five charts saved to outputs/:

  1. cycle_time_distribution.png  — histogram + SLA reference lines
  2. breach_by_segment.png        — bar chart: SLA breach rate by asset class & complexity
  3. backlog_trend.png            — monthly backlog time-series
  4. stage_breakdown.png          — pie/bar of cycle time by pipeline stage
  5. breach_drivers.png           — regression coefficients with CI bars
"""

from __future__ import annotations

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# ── Shared theme (sys.path set by run_mvp.py) ────────────────────────────────
try:
    from shared.plot_theme import COLORS, apply_plotly_theme  # noqa: F401
except ImportError:
    # Fallback minimal theme
    COLORS = {
        "bg": "#0f1419", "panel": "#1a2332", "text": "#e7ecf3",
        "muted": "#8b9bb4", "accent": "#2dd4bf", "accent2": "#38bdf8",
        "warn": "#f59e0b", "danger": "#f87171", "good": "#34d399",
        "grid": "#243044",
    }


def _style_ax(ax, fig=None):
    """Apply dark theme to a matplotlib axes."""
    bg = COLORS["bg"]
    panel = COLORS["panel"]
    text  = COLORS["text"]
    grid  = COLORS["grid"]
    if fig:
        fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel)
    ax.tick_params(colors=text, labelsize=9)
    ax.xaxis.label.set_color(text)
    ax.yaxis.label.set_color(text)
    ax.title.set_color(text)
    for spine in ax.spines.values():
        spine.set_edgecolor(grid)
    ax.grid(color=grid, linewidth=0.5, linestyle="--", alpha=0.5)


def generate_all_plots(df: pd.DataFrame, kpi_results, driver_results,
                       output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    _plot_cycle_distribution(df, output_dir)
    _plot_breach_by_segment(kpi_results, output_dir)
    _plot_backlog(kpi_results, output_dir)
    _plot_stage_breakdown(kpi_results, output_dir)
    _plot_breach_drivers(driver_results, output_dir)
    print(f"  → 5 plots saved to {output_dir}")


# ── Plot 1: Cycle-time distribution ─────────────────────────────────────────

def _plot_cycle_distribution(df: pd.DataFrame, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    for asset_class, sub in [("All", df)] + list(df.groupby("asset_class")):
        pass   # used in next block

    # Overall histogram
    ax = axes[0]
    _style_ax(ax, fig)
    ax.hist(df["cycle_time_days"], bins=40, color=COLORS["accent"], alpha=0.8, edgecolor="none")

    # Median and SLA reference lines
    med = df["cycle_time_days"].median()
    ax.axvline(med, color=COLORS["warn"], linestyle="--", linewidth=1.5, label=f"Median {med:.1f}d")
    # Weighted mean SLA
    mean_sla = df["sla_days"].mean()
    ax.axvline(mean_sla, color=COLORS["danger"], linestyle=":", linewidth=1.5, label=f"Avg SLA {mean_sla:.0f}d")

    ax.set_xlabel("Cycle Time (days)", color=COLORS["text"])
    ax.set_ylabel("Cases", color=COLORS["text"])
    ax.set_title("Cycle Time Distribution", color=COLORS["text"])
    leg = ax.legend(fontsize=8)
    leg.get_frame().set_facecolor(COLORS["panel"])
    for t in leg.get_texts():
        t.set_color(COLORS["text"])

    # Box by complexity
    ax2 = axes[1]
    _style_ax(ax2, fig)
    comp_order = ["Low", "Medium", "High"]
    data_by_comp = [df[df["complexity"] == c]["cycle_time_days"].values for c in comp_order]
    bp = ax2.boxplot(data_by_comp, patch_artist=True, labels=comp_order,
                     medianprops=dict(color=COLORS["warn"], linewidth=2),
                     whiskerprops=dict(color=COLORS["muted"]),
                     capprops=dict(color=COLORS["muted"]),
                     flierprops=dict(marker=".", color=COLORS["muted"], markersize=3))
    colors_box = [COLORS["good"], COLORS["accent"], COLORS["danger"]]
    for patch, c in zip(bp["boxes"], colors_box):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_xlabel("Complexity", color=COLORS["text"])
    ax2.set_ylabel("Cycle Time (days)", color=COLORS["text"])
    ax2.set_title("Cycle Time by Complexity", color=COLORS["text"])

    fig.tight_layout()
    fig.savefig(os.path.join(out, "cycle_time_distribution.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Plot 2: Breach rate by segment ──────────────────────────────────────────

def _plot_breach_by_segment(kpi, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    # Asset class
    ac = kpi.by_asset_class.sort_values("sla_breach_rate", ascending=True)
    ax = axes[0]
    _style_ax(ax, fig)
    bar_colors = [COLORS["danger"] if r > kpi.overall["sla_breach_rate"]
                  else COLORS["accent"] for r in ac["sla_breach_rate"]]
    bars = ax.barh(ac["segment_value"], ac["sla_breach_rate"] * 100, color=bar_colors, alpha=0.85)
    ax.axvline(kpi.overall["sla_breach_rate"] * 100, color=COLORS["warn"],
               linestyle="--", linewidth=1.5, label="Overall")
    ax.set_xlabel("SLA Breach Rate (%)", color=COLORS["text"])
    ax.set_title("Breach Rate by Asset Class", color=COLORS["text"])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    leg = ax.legend(fontsize=8)
    leg.get_frame().set_facecolor(COLORS["panel"])
    for t in leg.get_texts():
        t.set_color(COLORS["text"])
    for bar, v in zip(bars, ac["sla_breach_rate"]):
        ax.text(v * 100 + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{v:.1%}", va="center", ha="left", fontsize=8, color=COLORS["text"])

    # Complexity
    cp = kpi.by_complexity.sort_values("sla_breach_rate", ascending=True)
    ax2 = axes[1]
    _style_ax(ax2, fig)
    bar_colors2 = [COLORS["danger"] if r > kpi.overall["sla_breach_rate"]
                   else COLORS["accent"] for r in cp["sla_breach_rate"]]
    bars2 = ax2.barh(cp["segment_value"], cp["sla_breach_rate"] * 100,
                     color=bar_colors2, alpha=0.85)
    ax2.axvline(kpi.overall["sla_breach_rate"] * 100, color=COLORS["warn"],
                linestyle="--", linewidth=1.5, label="Overall")
    ax2.set_xlabel("SLA Breach Rate (%)", color=COLORS["text"])
    ax2.set_title("Breach Rate by Complexity", color=COLORS["text"])
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    leg2 = ax2.legend(fontsize=8)
    leg2.get_frame().set_facecolor(COLORS["panel"])
    for t in leg2.get_texts():
        t.set_color(COLORS["text"])
    for bar, v in zip(bars2, cp["sla_breach_rate"]):
        ax2.text(v * 100 + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{v:.1%}", va="center", ha="left", fontsize=8, color=COLORS["text"])

    fig.tight_layout()
    fig.savefig(os.path.join(out, "breach_by_segment.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Plot 3: Backlog trend ────────────────────────────────────────────────────

def _plot_backlog(kpi, out: str) -> None:
    bt = kpi.backlog_timeseries
    fig, ax = plt.subplots(figsize=(11, 4))
    _style_ax(ax, fig)

    ax.fill_between(bt["month"], bt["backlog_total"], alpha=0.25, color=COLORS["accent"])
    ax.plot(bt["month"], bt["backlog_total"], color=COLORS["accent"], linewidth=2, label="Backlog")
    ax.plot(bt["month"], bt["breach_in_backlog"], color=COLORS["danger"],
            linewidth=1.5, linestyle="--", label="Breach cases in backlog")

    ax.set_xlabel("Month", color=COLORS["text"])
    ax.set_ylabel("Open Cases", color=COLORS["text"])
    ax.set_title("Monthly Backlog: Open Cases Over Time", color=COLORS["text"])
    leg = ax.legend(fontsize=8)
    leg.get_frame().set_facecolor(COLORS["panel"])
    for t in leg.get_texts():
        t.set_color(COLORS["text"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "backlog_trend.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Plot 4: Stage breakdown ──────────────────────────────────────────────────

def _plot_stage_breakdown(kpi, out: str) -> None:
    sb = kpi.stage_breakdown
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor(COLORS["bg"])

    # Bar chart
    ax = axes[0]
    _style_ax(ax, fig)
    stage_colors = [COLORS["accent2"], COLORS["accent"], COLORS["warn"], COLORS["muted"]]
    bars = ax.bar(sb["stage"], sb["mean_days"], color=stage_colors, alpha=0.85)
    ax.set_xlabel("Pipeline Stage", color=COLORS["text"])
    ax.set_ylabel("Mean Days", color=COLORS["text"])
    ax.set_title("Average Days per Stage", color=COLORS["text"])
    for bar, v in zip(bars, sb["mean_days"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{v:.1f}d", ha="center", va="bottom", fontsize=9, color=COLORS["text"])

    # Pie chart
    ax2 = axes[1]
    ax2.set_facecolor(COLORS["bg"])
    wedges, texts, autotexts = ax2.pie(
        sb["mean_days"],
        labels=sb["stage"],
        autopct="%1.1f%%",
        colors=stage_colors,
        startangle=90,
        pctdistance=0.75,
        textprops={"color": COLORS["text"], "fontsize": 9},
    )
    for at in autotexts:
        at.set_color(COLORS["bg"])
        at.set_fontsize(8)
    ax2.set_title("Cycle Time Composition", color=COLORS["text"])

    fig.tight_layout()
    fig.savefig(os.path.join(out, "stage_breakdown.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Plot 5: Breach drivers (regression coefficients) ─────────────────────────

def _plot_breach_drivers(driver_results, out: str) -> None:
    reg = driver_results.regression
    summ = reg.summary_df.copy()

    # Exclude intercept; keep top 15 by |coef|
    summ = summ[summ["feature"] != "intercept"].copy()
    summ = summ.sort_values("coef", ascending=True)

    # Shorten feature names for readability
    summ["label"] = (
        summ["feature"]
        .str.replace("asset_class_", "AC: ", regex=False)
        .str.replace("complexity_", "Cx: ", regex=False)
        .str.replace("region_", "Reg: ", regex=False)
        .str.replace("rating_action_", "RA: ", regex=False)
        .str.replace("workload_quartile_", "WL: ", regex=False)
        .str.replace("workload_z", "Workload (z)", regex=False)
    )

    fig, ax = plt.subplots(figsize=(10, max(5, len(summ) * 0.4)))
    _style_ax(ax, fig)

    colors = [COLORS["danger"] if s else COLORS["muted"] for s in summ["significant"]]
    ci = 1.96 * summ["std_err"]
    ax.barh(summ["label"], summ["coef"] * 100, xerr=ci * 100,
            color=colors, alpha=0.80, ecolor=COLORS["muted"],
            error_kw={"linewidth": 0.8})
    ax.axvline(0, color=COLORS["warn"], linewidth=1.2, linestyle="--")
    ax.set_xlabel("Marginal Effect on P(Breach) (pp)", color=COLORS["text"])
    ax.set_title("Regression Drivers of SLA Breach\n(red = significant at 5%)", color=COLORS["text"])

    fig.tight_layout()
    fig.savefig(os.path.join(out, "breach_drivers.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
