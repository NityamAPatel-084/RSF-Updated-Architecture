"""Retail Sales Forecasting — Interactive Streamlit Dashboard."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from utils.forecasting import (
    forecast_future_months,
    load_trained_artifacts,
    predict_single_order,
    train_and_save_all,
)
from utils.preprocessing import (
    DATA_DIR,
    MODELS_DIR,
    build_monthly_series,
    build_order_features,
    load_raw_data,
)
from utils.visualization import (
    COLOR_GB,
    COLOR_RF,
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison_bars,
    plot_monthly_history_and_forecast,
    plot_monthly_holdout,
    plot_residuals,
    plot_revenue_by_category,
)

st.set_page_config(
    page_title="Retail Sales Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #f6f8fa;
        border: 1px solid #e1e4e8;
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading forecasting models...")
def get_artifacts():
    return load_trained_artifacts(MODELS_DIR, DATA_DIR, auto_retrain=True)


@st.cache_data
def get_eda_data():
    raw = load_raw_data(DATA_DIR)
    monthly = build_monthly_series(raw["orders"], exclude_partial_last_month=True)
    merged, _, _ = build_order_features(
        raw["orders"],
        raw["accounts"],
        raw["sales_reps"],
        raw["region"],
        raw["web_events"],
    )
    return raw, monthly, merged


# Ensure trained artifacts exist
if not (MODELS_DIR / "model_metadata.json").exists():
    st.warning("No saved models found in `models/`. Click below to train and save them now.")
    if st.button("Train Gradient Boosting & Random Forest", type="primary"):
        with st.spinner("Training models and saving artifacts into models/..."):
            train_and_save_all(DATA_DIR, MODELS_DIR)
        st.cache_resource.clear()
        st.rerun()
    st.stop()

artifacts = get_artifacts()
metadata = artifacts["metadata"]
raw, monthly_history, merged_orders = get_eda_data()

winner_key = metadata["winner_order_model"]
winner_info = metadata["order_models"][winner_key]
gb_info = metadata["order_models"]["gradient_boosting"]
rf_info = metadata["order_models"]["random_forest"]
mf_info = metadata["monthly_forecasting"]
he_info = mf_info["holdout_evaluation"]

# =============================================================================
# SIDEBAR
# =============================================================================
st.sidebar.title("📈 Forecasting Controls")
view = st.sidebar.radio(
    "Navigate",
    [
        "Future Revenue Forecast",
        "Single Order Predictor",
        "Model Performance",
        "Data Explorer (EDA)",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Saved Model Snapshot")
st.sidebar.success(
    f"**Top Order Model:** {winner_info['label']}\n\n"
    f"- **GB Test R²:** `{gb_info['metrics']['test']['r2']:.4f}`\n"
    f"- **RF Test R²:** `{rf_info['metrics']['test']['r2']:.4f}`\n"
    f"- **Trained:** {metadata['trained_at']}"
)

if st.sidebar.button("🔄 Retrain & Save Models", width="stretch"):
    with st.spinner("Retraining models and updating models/..."):
        train_and_save_all(DATA_DIR, MODELS_DIR)
    st.cache_resource.clear()
    st.cache_data.clear()
    st.sidebar.success("Models retrained and saved!")
    st.rerun()

# =============================================================================
# HEADER
# =============================================================================
st.title("Retail Sales Forecasting Dashboard")
st.caption(
    f"Powered by saved Gradient Boosting & Random Forest models · "
    f"{metadata['data_summary']['total_orders']:,} orders "
    f"({metadata['data_summary']['date_start']} to {metadata['data_summary']['date_end']})"
)

# =============================================================================
# VIEW 1: FUTURE REVENUE FORECAST
# =============================================================================
if view == "Future Revenue Forecast":
    st.subheader("Future Monthly Revenue Forecast")
    st.markdown(
        "Uses a **degree-2 log-trend (Ridge with tangent continuation)** combined with **Gradient Boosting** and "
        "**Random Forest** residual models trained on complete monthly observations "
        f"({mf_info['date_range']['start']} to {mf_info['date_range']['end']}). "
        "The partial trailing month (Jan 2017, 1 day of orders) is excluded to avoid distorting the forecast."
    )

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        horizon = st.slider("Forecast Horizon (months ahead)", min_value=1, max_value=12, value=6)
    with c2:
        show_gb = st.checkbox("Gradient Boosting", value=True)
    with c3:
        show_rf = st.checkbox("Random Forest", value=True)
    with c4:
        show_ens = st.checkbox("Ensemble Avg", value=True)

    show_band = st.checkbox("Show indicative uncertainty band (based on backtest RMSE)", value=True)

    forecast_df = forecast_future_months(artifacts, horizon=horizon)

    total_ens = float(forecast_df["ensemble"].sum())
    avg_ens = float(forecast_df["ensemble"].mean())
    last_3_avg = float(monthly_history["total_amt_usd"].iloc[-3:].mean())
    delta_pct = ((avg_ens - last_3_avg) / last_3_avg) * 100.0 if last_3_avg > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Projected {horizon}-Mo Revenue", f"${total_ens:,.0f}")
    k2.metric("Projected Monthly Avg", f"${avg_ens:,.0f}", f"{delta_pct:+.1f}% vs last 3-mo avg")
    k3.metric("Last Complete Month", f"${monthly_history['total_amt_usd'].iloc[-1]:,.0f}", monthly_history["date"].iloc[-1].strftime("%b %Y"))
    k4.metric("Backtest Ensemble R²", f"{he_info['ensemble']['r2']:.4f}", f"RMSE ${he_info['ensemble']['rmse']:,.0f}")

    fig_fc = plot_monthly_history_and_forecast(
        monthly_history=monthly_history,
        forecast_df=forecast_df,
        show_gb=show_gb,
        show_rf=show_rf,
        show_ensemble=show_ens,
        show_band=show_band,
    )
    st.plotly_chart(fig_fc, width="stretch")

    st.markdown("#### Forecast Table")
    display_df = forecast_df.copy()
    display_df["Month"] = display_df["date"].dt.strftime("%Y-%m (%b %Y)")
    display_df = display_df[
        ["Month", "gradient_boosting", "random_forest", "ensemble", "lower_bound", "upper_bound"]
    ].rename(
        columns={
            "gradient_boosting": "Gradient Boosting ($)",
            "random_forest": "Random Forest ($)",
            "ensemble": "Ensemble Avg ($)",
            "lower_bound": "Lower Band ($)",
            "upper_bound": "Upper Band ($)",
        }
    )
    st.dataframe(
        display_df.style.format(
            {
                "Gradient Boosting ($)": "${:,.2f}",
                "Random Forest ($)": "${:,.2f}",
                "Ensemble Avg ($)": "${:,.2f}",
                "Lower Band ($)": "${:,.2f}",
                "Upper Band ($)": "${:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Forecast CSV",
        data=csv_bytes,
        file_name=f"retail_sales_forecast_{horizon}m.csv",
        mime="text/csv",
    )

    with st.expander("View 6-Month Recursive Backtest"):
        st.plotly_chart(plot_monthly_holdout(he_info["records"]), width="stretch")
        bt_rows = [
            {
                "Model": label,
                "Backtest R²": he_info[k]["r2"],
                "RMSE ($)": he_info[k]["rmse"],
                "MAE ($)": he_info[k]["mae"],
            }
            for k, label in [
                ("gradient_boosting", "Gradient Boosting"),
                ("random_forest", "Random Forest"),
                ("ensemble", "Ensemble Avg (GB + RF)"),
            ]
        ]
        st.dataframe(
            pd.DataFrame(bt_rows).style.format(
                {"Backtest R²": "{:.4f}", "RMSE ($)": "${:,.2f}", "MAE ($)": "${:,.2f}"}
            ),
            width="stretch",
            hide_index=True,
        )

# =============================================================================
# VIEW 2: SINGLE ORDER PREDICTOR
# =============================================================================
elif view == "Single Order Predictor":
    st.subheader("Single Order Sales Predictor")
    st.markdown(
        "Predict `total_amt_usd` for a prospective order using the saved "
        "`models/gradient_boosting.pkl` and `models/random_forest.pkl` models."
    )

    regions = sorted(metadata["region_map"].keys())
    channels = sorted(metadata["channel_map"].keys())

    with st.form("order_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            order_date = st.date_input("Order Date", value=date(2017, 2, 15))
            region = st.selectbox("Region", regions)
            channel = st.selectbox("Primary Web Channel", channels)
        with col2:
            standard_qty = st.number_input("Standard Qty", min_value=0, max_value=50000, value=250, step=10)
            gloss_qty = st.number_input("Gloss Qty", min_value=0, max_value=50000, value=120, step=10)
            poster_qty = st.number_input("Poster Qty", min_value=0, max_value=50000, value=80, step=10)
        with col3:
            reg_def = metadata["region_defaults"].get(region, {"lat": 39.8, "long": -98.5, "web_event_count": 20.0})
            web_event_count = st.number_input(
                "Account Web Event Count",
                min_value=0.0,
                max_value=5000.0,
                value=float(reg_def["web_event_count"]),
                step=1.0,
            )
            lat = st.number_input("Latitude", value=float(reg_def["lat"]), format="%.4f")
            long_val = st.number_input("Longitude", value=float(reg_def["long"]), format="%.4f")

        submitted = st.form_submit_button("Predict Order Value", type="primary")

    if submitted:
        preds = predict_single_order(
            {
                "order_date": order_date,
                "region": region,
                "channel": channel,
                "standard_qty": standard_qty,
                "gloss_qty": gloss_qty,
                "poster_qty": poster_qty,
                "web_event_count": web_event_count,
                "lat": lat,
                "long": long_val,
            },
            artifacts,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gradient Boosting", f"${preds['gradient_boosting']:,.2f}")
        m2.metric("Random Forest", f"${preds['random_forest']:,.2f}")
        m3.metric("Ensemble Avg", f"${preds['ensemble']:,.2f}")
        m4.metric("Total Quantity", f"{preds['total_qty']:,} units")

        st.info(
            f"**Data note (pricing identity):** In the historical dataset, unit prices are fixed "
            f"(`standard = $4.99`, `gloss = $7.49`, `poster = $8.12`), giving an exact arithmetic total of "
            f"**${preds['exact_price_formula']:,.2f}**. Tree models approximate this relationship and "
            f"cannot extrapolate beyond the largest orders seen in training."
        )

# =============================================================================
# VIEW 3: MODEL PERFORMANCE
# =============================================================================
elif view == "Model Performance":
    st.subheader("Saved Model Evaluation (Real Metrics)")
    sp = metadata["split"]
    st.caption(
        f"Chronological 80-10-10 split · "
        f"Train: {sp['train_rows']:,} ({sp['train_range'][0]} → {sp['train_range'][1]}) · "
        f"Val: {sp['val_rows']:,} ({sp['val_range'][0]} → {sp['val_range'][1]}) · "
        f"Test: {sp['test_rows']:,} ({sp['test_range'][0]} → {sp['test_range'][1]})"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Winner (Test R²)", winner_info["label"], f"{winner_info['metrics']['test']['r2']:.4f}")
    k2.metric("GB Test RMSE", f"${gb_info['metrics']['test']['rmse']:,.2f}", f"MAE ${gb_info['metrics']['test']['mae']:,.2f}")
    k3.metric("RF Test RMSE", f"${rf_info['metrics']['test']['rmse']:,.2f}", f"MAE ${rf_info['metrics']['test']['mae']:,.2f}")
    k4.metric("Max Order in Data", f"${metadata['data_summary']['max_order_usd']:,.2f}", "Heavy tail outlier")

    st.plotly_chart(plot_model_comparison_bars(metadata), width="stretch")

    # Full metrics table
    table_rows = []
    for key in ["gradient_boosting", "random_forest"]:
        info = metadata["order_models"][key]
        for split_name in ["train", "val", "test"]:
            m = info["metrics"][split_name]
            table_rows.append(
                {
                    "Model": info["label"],
                    "Split": split_name.capitalize(),
                    "R²": m["r2"],
                    "RMSE ($)": m["rmse"],
                    "MAE ($)": m["mae"],
                }
            )
    st.dataframe(
        pd.DataFrame(table_rows).style.format(
            {"R²": "{:.4f}", "RMSE ($)": "${:,.2f}", "MAE ($)": "${:,.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    selected_eval = st.selectbox("Inspect Model Diagnostics", ["Gradient Boosting", "Random Forest"])
    pred_col = "gb_pred" if selected_eval == "Gradient Boosting" else "rf_pred"
    model_key = "gradient_boosting" if selected_eval == "Gradient Boosting" else "random_forest"
    color = COLOR_GB if model_key == "gradient_boosting" else COLOR_RF

    test_preds_df = pd.DataFrame(metadata["test_predictions"])
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_actual_vs_predicted(test_preds_df, pred_col, selected_eval), width="stretch")
    with c2:
        st.plotly_chart(plot_residuals(test_preds_df, pred_col, selected_eval), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_feature_importance(
                metadata["order_models"][model_key]["feature_importance"],
                f"Order-Level Feature Importance — {selected_eval}",
                color=color,
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            plot_feature_importance(
                mf_info["feature_importance"][model_key],
                f"Monthly Residual Feature Importance — {selected_eval}",
                color=color,
            ),
            width="stretch",
        )

    st.warning(
        "**Technical Transparency Note:** `total_amt_usd` in `orders.csv` is an exact linear function of "
        "`standard_qty`, `gloss_qty`, and `poster_qty`. For multi-month revenue planning where future order "
        "quantities are unknown, use the **Future Revenue Forecast** tab (which uses only historical "
        "revenue lags and seasonality with a log-linear trend)."
    )

# =============================================================================
# VIEW 4: DATA EXPLORER (EDA)
# =============================================================================
else:
    st.subheader("Exploratory Data Analysis")
    ds = metadata["data_summary"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Revenue", f"${ds['total_revenue_usd']:,.0f}")
    k2.metric("Total Orders", f"{ds['total_orders']:,}")
    k3.metric("Avg Order Value", f"${ds['avg_order_usd']:,.2f}")
    k4.metric("Accounts / Reps", f"{ds['total_accounts']} / {ds['total_sales_reps']}")

    st.plotly_chart(plot_correlation_heatmap(raw["orders"]), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_revenue_by_category(merged_orders, "name_region", "Total Revenue by Region", COLOR_GB),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            plot_revenue_by_category(merged_orders, "primary_channel", "Total Revenue by Primary Web Channel", COLOR_RF),
            width="stretch",
        )

    st.markdown("#### Historical Monthly Sales Table")
    st.dataframe(
        monthly_history[["date", "total_amt_usd", "order_count", "total_qty"]]
        .assign(date=lambda d: d["date"].dt.strftime("%Y-%m"))
        .rename(
            columns={
                "date": "Month",
                "total_amt_usd": "Revenue ($)",
                "order_count": "Orders",
                "total_qty": "Total Units",
            }
        )
        .style.format({"Revenue ($)": "${:,.2f}", "Orders": "{:,}", "Total Units": "{:,}"}),
        width="stretch",
        hide_index=True,
    )
