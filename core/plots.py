"""Plotly and Matplotlib visualizers using a consistent dark industrial theme."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

INDUSTRIAL_BG = "#0E1117"
INDUSTRIAL_SURFACE = "#161B22"
INDUSTRIAL_GRID = "#262E3D"
INDUSTRIAL_TEXT = "#E6EDF3"

MODEL_COLORS = {
    "PatchCore": "#38BDF8",
    "PaDiM": "#A78BFA",
    "AnomalyDINO": "#F59E0B",
    "Dinomaly": "#10B981",
    "EfficientAd": "#10B981",
}


def _apply_dark_layout(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=title,
        paper_bgcolor=INDUSTRIAL_BG,
        plot_bgcolor=INDUSTRIAL_SURFACE,
        font={"color": INDUSTRIAL_TEXT, "family": "Inter, Segoe UI, sans-serif"},
        xaxis={"title": xaxis_title, "gridcolor": INDUSTRIAL_GRID, "zerolinecolor": INDUSTRIAL_GRID},
        yaxis={"title": yaxis_title, "gridcolor": INDUSTRIAL_GRID, "zerolinecolor": INDUSTRIAL_GRID},
        legend={"bgcolor": "rgba(22, 27, 34, 0.8)", "bordercolor": INDUSTRIAL_GRID, "borderwidth": 1},
        margin={"l": 50, "r": 25, "t": 55, "b": 50},
    )
    return fig


def plot_large_metric_bar(df: pd.DataFrame, metric: str, dataset_label: str) -> go.Figure:
    """Bar chart of selected metric per category for large-dataset results."""
    ordered = df.sort_values(metric, ascending=False)
    fig = px.bar(
        ordered,
        x="category",
        y=metric,
        color=metric,
        color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
        text=ordered[metric].map(lambda v: f"{v:.3f}"),
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, min(1.08, max(1.0, float(ordered[metric].max()) * 1.08))])
    return _apply_dark_layout(
        fig,
        title=f"{dataset_label} — {metric} by Category",
        xaxis_title="Category",
        yaxis_title=metric,
    )


def plot_large_auroc_vs_speed(df: pd.DataFrame, dataset_label: str) -> go.Figure:
    """Scatter plot of Image-AUROC vs inference latency (ms/image)."""
    fig = px.scatter(
        df,
        x="inference_ms",
        y="image_auroc",
        size="pixel_auroc" if "pixel_auroc" in df.columns else None,
        color="model" if "model" in df.columns else None,
        color_discrete_map=MODEL_COLORS,
        hover_name="category",
        text="category",
    )
    fig.update_traces(textposition="top center")
    return _apply_dark_layout(
        fig,
        title=f"{dataset_label} — Image-AUROC vs Inference Latency",
        xaxis_title="Inference Time (ms / image)",
        yaxis_title="Image-AUROC",
    )


def plot_fewshot_curve(
    df: pd.DataFrame,
    metric: str,
    title: str,
    reference_value: float | None = None,
    reference_label: str = "Dinomaly (Full Data)",
) -> go.Figure:
    """Line plot of metric vs k with +/- 1 std error bars across random seeds."""
    grouped = (
        df.groupby(["model", "k"], as_index=False)[metric]
        .agg(mean="mean", std="std")
        .fillna(0.0)
        .sort_values("k")
    )
    fig = go.Figure()
    for model_name in grouped["model"].unique():
        sub = grouped[grouped["model"] == model_name]
        color = MODEL_COLORS.get(model_name, "#E6EDF3")
        fig.add_trace(
            go.Scatter(
                x=sub["k"],
                y=sub["mean"],
                mode="lines+markers",
                name=model_name,
                line={"color": color, "width": 2.5},
                marker={"size": 8, "color": color},
                error_y={"type": "data", "array": sub["std"], "visible": True, "color": color},
            )
        )

    if reference_value is not None and not np.isnan(reference_value):
        fig.add_hline(
            y=float(reference_value),
            line_dash="dash",
            line_color=MODEL_COLORS["Dinomaly"],
            annotation_text=f"{reference_label}: {reference_value:.3f}",
            annotation_position="top left",
        )

    fig.update_xaxes(type="category")
    return _apply_dark_layout(fig, title=title, xaxis_title="k (Normal Shots)", yaxis_title=metric)


def plot_fewshot_timing(df: pd.DataFrame, time_col: str, title: str, y_label: str) -> go.Figure:
    """Line plot of fit time or inference latency vs k."""
    grouped = (
        df.groupby(["model", "k"], as_index=False)[time_col]
        .agg(mean="mean", std="std")
        .fillna(0.0)
        .sort_values("k")
    )
    fig = go.Figure()
    for model_name in grouped["model"].unique():
        sub = grouped[grouped["model"] == model_name]
        color = MODEL_COLORS.get(model_name, "#E6EDF3")
        fig.add_trace(
            go.Scatter(
                x=sub["k"],
                y=sub["mean"],
                mode="lines+markers",
                name=model_name,
                line={"color": color, "width": 2.2},
                marker={"size": 7},
                error_y={"type": "data", "array": sub["std"], "visible": True},
            )
        )
    fig.update_xaxes(type="category")
    return _apply_dark_layout(fig, title=title, xaxis_title="k (Normal Shots)", yaxis_title=y_label)


def plot_fewshot_category_heatmap(df: pd.DataFrame, category: str, metric: str = "image_auroc") -> go.Figure:
    """Heatmap of (model x k) mean AUROC for a selected category."""
    sub = df[df["category"] == category]
    pivot = sub.pivot_table(index="model", columns="k", values=metric, aggfunc="mean")
    fig = px.imshow(
        pivot,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        zmin=0.5,
        zmax=1.0,
    )
    return _apply_dark_layout(
        fig,
        title=f"{category} — {metric} (Model x k)",
        xaxis_title="k (Normal Shots)",
        yaxis_title="Model",
    )


def plot_roc_curves(roc_entries: list[dict[str, Any]], title: str) -> plt.Figure:
    """Matplotlib ROC curves on dark industrial canvas for selected category and k."""
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.2, 4.6), facecolor=INDUSTRIAL_BG)
    ax.set_facecolor(INDUSTRIAL_SURFACE)

    for entry in roc_entries:
        model_name = entry["model"]
        color = MODEL_COLORS.get(model_name, "#E6EDF3")
        ax.plot(
            entry["fpr"],
            entry["tpr"],
            label=f"{model_name} (AUROC = {entry['auroc']:.3f})",
            color=color,
            linewidth=2.2,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, label="Random (0.500)")
    ax.set_title(title, color=INDUSTRIAL_TEXT, fontsize=11, pad=10)
    ax.set_xlabel("False Positive Rate", color=INDUSTRIAL_TEXT)
    ax.set_ylabel("True Positive Rate", color=INDUSTRIAL_TEXT)
    ax.grid(color=INDUSTRIAL_GRID, linestyle=":", linewidth=0.8)
    ax.legend(loc="lower right", facecolor=INDUSTRIAL_BG, edgecolor=INDUSTRIAL_GRID, fontsize=9)
    fig.tight_layout()
    return fig


def plot_calibration_distribution(
    calibration: dict[str, Any] | None,
    test_norm_score: float,
    threshold: float,
) -> go.Figure:
    """Distribution of calibrated normal scores with test score and threshold markers."""
    from core.utils import normalize_score

    fig = go.Figure()
    if calibration and calibration.get("samples"):
        norm_samples = [normalize_score(s, calibration) for s in calibration["samples"]]
        fig.add_trace(
            go.Histogram(
                x=norm_samples,
                nbinsx=20,
                name="Normal Calibration Samples",
                marker_color="#38BDF8",
                opacity=0.72,
            )
        )
    else:
        # Fallback reference bell when checkpoint has no stored calibration samples.
        x_ref = np.linspace(0.05, 0.50, 40)
        fig.add_trace(
            go.Scatter(
                x=x_ref,
                y=np.exp(-0.5 * ((x_ref - 0.25) / 0.1) ** 2),
                mode="lines",
                name="Nominal Reference",
                line={"color": "#38BDF8"},
            )
        )

    fig.add_vline(
        x=float(threshold),
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_position="top left",
    )
    test_color = "#10B981" if test_norm_score < threshold else "#EF4444"
    fig.add_vline(
        x=float(test_norm_score),
        line_width=3,
        line_color=test_color,
        annotation_text=f"Test Image ({test_norm_score:.3f})",
        annotation_position="top right",
    )
    fig.update_xaxes(range=[0.0, 1.05])
    return _apply_dark_layout(
        fig,
        title="Calibration Normal Score Distribution vs Test Image",
        xaxis_title="Normalized Anomaly Score [0, 1]",
        yaxis_title="Count",
    )
