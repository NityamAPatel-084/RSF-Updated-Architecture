"""Plotly visualization helpers for EDA, model evaluation, and forecasts."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLOR_HIST = "#1f2937"
COLOR_GB = "#2e7d32"
COLOR_RF = "#1565c0"
COLOR_ENS = "#ef6c00"
COLOR_TREND = "#78909c"


def plot_monthly_history_and_forecast(
    monthly_history: pd.DataFrame,
    forecast_df: pd.DataFrame,
    show_gb: bool = True,
    show_rf: bool = True,
    show_ensemble: bool = True,
    show_band: bool = True,
) -> go.Figure:
    """Plot historical monthly revenue alongside future GB, RF & ensemble forecasts."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=monthly_history["date"],
            y=monthly_history["total_amt_usd"],
            mode="lines+markers",
            name="Historical Revenue",
            line=dict(color=COLOR_HIST, width=2.5),
            marker=dict(size=5),
            hovertemplate="%{x|%b %Y}<br>Actual: $%{y:,.2f}<extra></extra>",
        )
    )

    if not forecast_df.empty:
        # Bridge line from last historical point to first forecast point
        last_date = monthly_history["date"].iloc[-1]
        last_val = monthly_history["total_amt_usd"].iloc[-1]

        if show_band:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
                    y=pd.concat([forecast_df["upper_bound"], forecast_df["lower_bound"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(239, 108, 0, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="Indicative Forecast Band",
                )
            )

        if show_gb:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([pd.Series([last_date]), forecast_df["date"]]),
                    y=pd.concat([pd.Series([last_val]), forecast_df["gradient_boosting"]]),
                    mode="lines+markers",
                    name="Gradient Boosting",
                    line=dict(color=COLOR_GB, width=2.5, dash="dash"),
                    marker=dict(size=6),
                    hovertemplate="%{x|%b %Y}<br>GB Forecast: $%{y:,.2f}<extra></extra>",
                )
            )

        if show_rf:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([pd.Series([last_date]), forecast_df["date"]]),
                    y=pd.concat([pd.Series([last_val]), forecast_df["random_forest"]]),
                    mode="lines+markers",
                    name="Random Forest",
                    line=dict(color=COLOR_RF, width=2.5, dash="dot"),
                    marker=dict(size=6),
                    hovertemplate="%{x|%b %Y}<br>RF Forecast: $%{y:,.2f}<extra></extra>",
                )
            )

        if show_ensemble:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([pd.Series([last_date]), forecast_df["date"]]),
                    y=pd.concat([pd.Series([last_val]), forecast_df["ensemble"]]),
                    mode="lines+markers",
                    name="Ensemble Avg (GB + RF)",
                    line=dict(color=COLOR_ENS, width=3),
                    marker=dict(size=7),
                    hovertemplate="%{x|%b %Y}<br>Ensemble: $%{y:,.2f}<extra></extra>",
                )
            )

    fig.update_layout(
        title="Historical Monthly Sales & Future Revenue Forecast",
        xaxis_title="Month",
        yaxis_title="Revenue (USD)",
        yaxis_tickprefix="$",
        hovermode="x unified",
        template="plotly_white",
        height=470,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_monthly_holdout(holdout_records: List[Dict[str, Any]]) -> go.Figure:
    """Compare actual vs. recursive GB/RF/Ensemble forecasts on the 6-month holdout."""
    hdf = pd.DataFrame(holdout_records)
    hdf["date"] = pd.to_datetime(hdf["date"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hdf["date"], y=hdf["actual"], mode="lines+markers",
            name="Actual", line=dict(color=COLOR_HIST, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["date"], y=hdf["gb_pred"], mode="lines+markers",
            name="Gradient Boosting", line=dict(color=COLOR_GB, width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["date"], y=hdf["rf_pred"], mode="lines+markers",
            name="Random Forest", line=dict(color=COLOR_RF, width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["date"], y=hdf["ensemble_pred"], mode="lines+markers",
            name="Ensemble Avg", line=dict(color=COLOR_ENS, width=2.5),
        )
    )
    fig.update_layout(
        title="Monthly Revenue Backtest (Last 6 Complete Months)",
        xaxis_title="Month",
        yaxis_title="Revenue (USD)",
        yaxis_tickprefix="$",
        hovermode="x unified",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_model_comparison_bars(metadata: Dict[str, Any]) -> go.Figure:
    """Grouped bar chart of real Train/Val/Test R² for GB and RF."""
    om = metadata["order_models"]
    models = ["Gradient Boosting", "Random Forest"]
    keys = ["gradient_boosting", "random_forest"]

    fig = go.Figure()
    for split_name, label, color in [
        ("train", "Train R²", "#455a64"),
        ("val", "Val R²", COLOR_RF),
        ("test", "Test R²", COLOR_GB),
    ]:
        vals = [om[k]["metrics"][split_name]["r2"] for k in keys]
        fig.add_trace(
            go.Bar(
                name=label,
                x=models,
                y=vals,
                marker_color=color,
                text=[f"{v:.4f}" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        title="Order-Level Model R² Across Train / Val / Test Splits",
        yaxis_title="R² Score",
        yaxis_range=[0, 1.15],
        barmode="group",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_actual_vs_predicted(
    test_preds: pd.DataFrame,
    pred_col: str,
    model_label: str,
) -> go.Figure:
    """Scatter plot of real test-set Actual vs. Predicted order values."""
    max_val = max(float(test_preds["actual"].max()), float(test_preds[pred_col].max()))
    color = COLOR_GB if pred_col == "gb_pred" else COLOR_RF

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_preds["actual"],
            y=test_preds[pred_col],
            mode="markers",
            name="Test Orders",
            marker=dict(color=color, opacity=0.65, size=7),
            hovertemplate="Date: %{customdata[0]}<br>Actual: $%{x:,.2f}<br>Predicted: $%{y:,.2f}<extra></extra>",
            customdata=test_preds[["date"]].values,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Perfect Prediction",
            line=dict(color="#c62828", dash="dash", width=2),
        )
    )
    fig.update_layout(
        title=f"Actual vs. Predicted Order Value — {model_label} (Test Set)",
        xaxis_title="Actual Order Amount (USD)",
        yaxis_title="Predicted Order Amount (USD)",
        xaxis_tickprefix="$",
        yaxis_tickprefix="$",
        template="plotly_white",
        height=410,
    )
    return fig


def plot_residuals(
    test_preds: pd.DataFrame,
    pred_col: str,
    model_label: str,
) -> go.Figure:
    """Histogram of real test-set residuals (actual - predicted)."""
    residuals = test_preds["actual"] - test_preds[pred_col]
    color = COLOR_GB if pred_col == "gb_pred" else COLOR_RF
    fig = go.Figure(
        data=[
            go.Histogram(
                x=residuals,
                nbinsx=35,
                marker_color=color,
                opacity=0.85,
                name="Residuals",
            )
        ]
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#c62828")
    fig.update_layout(
        title=f"Residual Distribution (Actual − Predicted) — {model_label}",
        xaxis_title="Error (USD)",
        yaxis_title="Order Count",
        xaxis_tickprefix="$",
        template="plotly_white",
        height=410,
    )
    return fig


def plot_feature_importance(
    importance_records: List[Dict[str, Any]],
    title: str,
    color: str = COLOR_GB,
    top_n: int = 10,
) -> go.Figure:
    """Horizontal bar chart of real model feature importances."""
    imp_df = pd.DataFrame(importance_records).head(top_n)
    fig = go.Figure(
        data=[
            go.Bar(
                x=imp_df["percentage"],
                y=imp_df["feature"],
                orientation="h",
                marker_color=color,
                text=imp_df["percentage"].apply(lambda v: f"{v:.2f}%"),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Importance (%)",
        yaxis_title="Feature",
        yaxis={"categoryorder": "total ascending"},
        template="plotly_white",
        height=390,
    )
    return fig


def plot_correlation_heatmap(orders_df: pd.DataFrame) -> go.Figure:
    """Correlation heatmap across numeric order columns."""
    cols = [
        "standard_qty",
        "gloss_qty",
        "poster_qty",
        "total",
        "standard_amt_usd",
        "gloss_amt_usd",
        "poster_amt_usd",
        "total_amt_usd",
    ]
    available = [c for c in cols if c in orders_df.columns]
    corr = orders_df[available].corr()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
        )
    )
    fig.update_layout(
        title="Correlation Heatmap (Orders Numeric Features)",
        template="plotly_white",
        height=450,
    )
    return fig


def plot_revenue_by_category(
    merged_df: pd.DataFrame,
    group_col: str,
    title: str,
    color: str = COLOR_GB,
) -> go.Figure:
    """Bar chart of total revenue grouped by region or web channel."""
    grouped = (
        merged_df.groupby(group_col, as_index=False)["total_amt_usd"]
        .sum()
        .sort_values("total_amt_usd", ascending=False)
    )
    fig = px.bar(
        grouped,
        x=group_col,
        y="total_amt_usd",
        title=title,
        labels={group_col: group_col.replace("_", " ").title(), "total_amt_usd": "Total Revenue (USD)"},
    )
    fig.update_traces(marker_color=color, texttemplate="$%{y:,.0f}", textposition="outside")
    fig.update_layout(template="plotly_white", height=380, yaxis_tickprefix="$")
    return fig
