"""Model training, persistence, loading, and forecasting utilities."""

from __future__ import annotations

import json
import pickle
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from utils.preprocessing import (
    DATA_DIR,
    MODELS_DIR,
    MONTHLY_FEATURES,
    ORDER_FEATURES,
    OTHER_MODELS_DIR,
    UNIT_PRICES,
    add_date_features,
    add_monthly_lag_features,
    build_monthly_series,
    build_order_features,
    compute_region_defaults,
    load_raw_data,
    split_orders_chronologically,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return R², RMSE, and MAE rounded cleanly for reporting."""
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
    }


def _feature_importance_records(model: Any, feature_names: List[str]) -> List[Dict[str, Any]]:
    importances = model.feature_importances_
    total = float(np.sum(importances)) or 1.0
    pairs = sorted(
        zip(feature_names, importances),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {
            "feature": name,
            "importance": round(float(val), 6),
            "percentage": round(float(val / total * 100.0), 2),
        }
        for name, val in pairs
    ]


def _save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _predict_trend_with_tangent(trend_model: Any, last_t: int, t_values: np.ndarray) -> np.ndarray:
    """Predict log-revenue trend, continuing linearly with the tangent slope after `last_t`.

    Prevents quadratic blowup at longer horizons while capturing historical acceleration.
    """
    t_arr = np.asarray(t_values, dtype=float).ravel()
    preds = np.empty_like(t_arr)
    y_last = float(trend_model.predict(np.array([[last_t]]))[0])
    y_prev = float(trend_model.predict(np.array([[max(0, last_t - 1)]]))[0])
    slope = y_last - y_prev

    in_sample = t_arr <= last_t
    if np.any(in_sample):
        preds[in_sample] = trend_model.predict(t_arr[in_sample].reshape(-1, 1))
    if np.any(~in_sample):
        preds[~in_sample] = y_last + slope * (t_arr[~in_sample] - last_t)
    return preds


def _fit_monthly_bundle(
    monthly_df: pd.DataFrame,
    holdout_months: int = 6,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train detrended monthly Gradient Boosting & Random Forest forecasting models.

    Tree models cannot extrapolate above the maximum target observed in training.
    Fitting a degree-2 Ridge trend on `log1p(total_amt_usd)` (with tangent slope
    continuation out-of-sample) and training GB/RF on the detrended residuals lets
    multi-step forecasts follow accelerating growth while modeling seasonality and lags.
    """
    df = monthly_df.copy().reset_index(drop=True)
    y_log = np.log1p(df["total_amt_usd"].values)
    t_all = df["t"].values.reshape(-1, 1)

    split_idx = len(df) - holdout_months
    last_train_t = int(df["t"].iloc[split_idx - 1])
    trend_eval = make_pipeline(PolynomialFeatures(2), Ridge(alpha=1.0))
    trend_eval.fit(t_all[:split_idx], y_log[:split_idx])
    df["trend_log"] = _predict_trend_with_tangent(trend_eval, last_train_t, df["t"].values)
    df["residual"] = y_log - df["trend_log"]

    feat_df = add_monthly_lag_features(df, target_col="residual").dropna().reset_index(drop=True)
    train_part = feat_df[feat_df["t"] < split_idx].copy()
    test_part = feat_df[feat_df["t"] >= split_idx].copy()

    # Evaluate using recursive multi-step forecasting on the holdout window
    gb_eval = GradientBoostingRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.85,
        random_state=42,
    )
    rf_eval = RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    gb_eval.fit(train_part[MONTHLY_FEATURES], train_part["residual"])
    rf_eval.fit(train_part[MONTHLY_FEATURES], train_part["residual"])

    history_res = list(df.iloc[:split_idx]["residual"].values)
    gb_preds_holdout = []
    rf_preds_holdout = []

    def _recursive_eval(model: Any, start_residuals: List[float]) -> List[float]:
        res_buf = list(start_residuals)
        preds_usd: List[float] = []
        for _, row in test_part.iterrows():
            month_num = int(row["month_num"])
            x_row = pd.DataFrame(
                [
                    {
                        "month_num": month_num,
                        "quarter": int(row["quarter"]),
                        "month_sin": float(np.sin(2.0 * np.pi * month_num / 12.0)),
                        "month_cos": float(np.cos(2.0 * np.pi * month_num / 12.0)),
                        "lag_1": res_buf[-1],
                        "lag_2": res_buf[-2],
                        "lag_3": res_buf[-3],
                        "roll_mean_3": float(np.mean(res_buf[-3:])),
                        "roll_std_3": float(np.std(res_buf[-3:], ddof=1)),
                    }
                ]
            )
            pred_res = float(model.predict(x_row[MONTHLY_FEATURES])[0])
            res_buf.append(pred_res)
            preds_usd.append(float(max(0.0, np.expm1(row["trend_log"] + pred_res))))
        return preds_usd

    gb_preds_holdout = _recursive_eval(gb_eval, history_res)
    rf_preds_holdout = _recursive_eval(rf_eval, history_res)
    ens_preds_holdout = [(g + r) / 2.0 for g, r in zip(gb_preds_holdout, rf_preds_holdout)]
    actual_holdout = test_part["total_amt_usd"].values

    holdout_metrics = {
        "holdout_months": holdout_months,
        "gradient_boosting": compute_metrics(actual_holdout, np.array(gb_preds_holdout)),
        "random_forest": compute_metrics(actual_holdout, np.array(rf_preds_holdout)),
        "ensemble": compute_metrics(actual_holdout, np.array(ens_preds_holdout)),
        "records": [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "actual": round(float(row["total_amt_usd"]), 2),
                "gb_pred": round(float(g), 2),
                "rf_pred": round(float(r), 2),
                "ensemble_pred": round(float(e), 2),
            }
            for (_, row), g, r, e in zip(
                test_part.iterrows(),
                gb_preds_holdout,
                rf_preds_holdout,
                ens_preds_holdout,
            )
        ],
    }

    # Refit final forecasting models on ALL complete monthly observations
    trend_full = make_pipeline(PolynomialFeatures(2), Ridge(alpha=1.0))
    trend_full.fit(t_all, y_log)
    df_full = df.copy()
    last_full_t = int(df_full["t"].iloc[-1])
    df_full["trend_log"] = _predict_trend_with_tangent(trend_full, last_full_t, df_full["t"].values)
    df_full["residual"] = y_log - df_full["trend_log"]
    feat_full = add_monthly_lag_features(df_full, target_col="residual").dropna().reset_index(drop=True)

    gb_full = GradientBoostingRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.85,
        random_state=42,
    )
    rf_full = RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    gb_full.fit(feat_full[MONTHLY_FEATURES], feat_full["residual"])
    rf_full.fit(feat_full[MONTHLY_FEATURES], feat_full["residual"])

    bundle = {
        "trend_model": trend_full,
        "gb_model": gb_full,
        "rf_model": rf_full,
        "last_date": df_full["date"].iloc[-1].strftime("%Y-%m-%d"),
        "last_t": int(df_full["t"].iloc[-1]),
        "last_residuals": [float(v) for v in df_full["residual"].iloc[-3:].values],
    }

    holdout_info = {
        "features": MONTHLY_FEATURES,
        "complete_months": int(len(df_full)),
        "date_range": {
            "start": df_full["date"].iloc[0].strftime("%Y-%m-%d"),
            "end": df_full["date"].iloc[-1].strftime("%Y-%m-%d"),
        },
        "method": "Degree-2 log-trend (Ridge, tangent continuation) + GB & RF residual models",
        "holdout_evaluation": holdout_metrics,
        "feature_importance": {
            "gradient_boosting": _feature_importance_records(gb_full, MONTHLY_FEATURES),
            "random_forest": _feature_importance_records(rf_full, MONTHLY_FEATURES),
        },
    }
    return bundle, holdout_info


def train_and_save_all(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Run full preprocessing, train GB & RF models, and persist artifacts to `models/`."""
    models_dir = Path(models_dir)
    other_dir = models_dir / "other_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data(data_dir)
    orders = raw["orders"]
    accounts = raw["accounts"]
    sales_reps = raw["sales_reps"]
    region = raw["region"]
    web_events = raw["web_events"]

    # 1. Chronological 80-10-10 split for order-level prediction
    orders_train, orders_val, orders_test = split_orders_chronologically(orders, 0.80, 0.10)
    cutoff_train = orders_train["occurred_at"].max()
    cutoff_val = orders_val["occurred_at"].max()
    cutoff_test = orders_test["occurred_at"].max()

    train_merged, region_map, channel_map = build_order_features(
        orders_train, accounts, sales_reps, region, web_events, web_cutoff=cutoff_train
    )
    val_merged, _, _ = build_order_features(
        orders_val,
        accounts,
        sales_reps,
        region,
        web_events,
        web_cutoff=cutoff_val,
        region_map=region_map,
        channel_map=channel_map,
    )
    test_merged, _, _ = build_order_features(
        orders_test,
        accounts,
        sales_reps,
        region,
        web_events,
        web_cutoff=cutoff_test,
        region_map=region_map,
        channel_map=channel_map,
    )

    train_means = train_merged[ORDER_FEATURES].mean().to_dict()
    X_train = train_merged[ORDER_FEATURES].fillna(train_means)
    X_val = val_merged[ORDER_FEATURES].fillna(train_means)
    X_test = test_merged[ORDER_FEATURES].fillna(train_means)

    y_train = train_merged["total_amt_usd"].values
    y_val = val_merged["total_amt_usd"].values
    y_test = test_merged["total_amt_usd"].values

    # Train Gradient Boosting (top model)
    gb_model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        random_state=42,
    )
    gb_model.fit(X_train, y_train)

    # Train Random Forest (runner-up)
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # Evaluate order-level models
    gb_preds_train = gb_model.predict(X_train)
    gb_preds_val = gb_model.predict(X_val)
    gb_preds_test = gb_model.predict(X_test)

    rf_preds_train = rf_model.predict(X_train)
    rf_preds_val = rf_model.predict(X_val)
    rf_preds_test = rf_model.predict(X_test)

    # Save order-level models in models/
    _save_pickle(gb_model, models_dir / "gradient_boosting.pkl")
    _save_pickle(rf_model, models_dir / "random_forest.pkl")

    # 2. Train monthly revenue forecasting models (trend + GB/RF residual)
    monthly_df = build_monthly_series(orders, exclude_partial_last_month=True)
    monthly_bundle, monthly_meta = _fit_monthly_bundle(monthly_df, holdout_months=6)

    _save_pickle(monthly_bundle["gb_model"], other_dir / "monthly_gradient_boosting.pkl")
    _save_pickle(monthly_bundle["rf_model"], other_dir / "monthly_random_forest.pkl")
    _save_pickle(monthly_bundle["trend_model"], other_dir / "monthly_trend_ridge.pkl")

    # Determine winner by Test R²
    gb_test_r2 = r2_score(y_test, gb_preds_test)
    rf_test_r2 = r2_score(y_test, rf_preds_test)
    winner = "gradient_boosting" if gb_test_r2 >= rf_test_r2 else "random_forest"

    test_predictions = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "region": str(reg),
            "actual": round(float(act), 2),
            "gb_pred": round(float(gp), 2),
            "rf_pred": round(float(rp), 2),
        }
        for dt, reg, act, gp, rp in zip(
            test_merged["occurred_at"],
            test_merged["name_region"],
            y_test,
            gb_preds_test,
            rf_preds_test,
        )
    ]

    metadata: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "target": "total_amt_usd",
        "unit_prices": UNIT_PRICES,
        "winner_order_model": winner,
        "data_summary": {
            "total_orders": int(len(orders)),
            "total_accounts": int(len(accounts)),
            "total_sales_reps": int(len(sales_reps)),
            "total_regions": int(len(region)),
            "total_web_events": int(len(web_events)),
            "date_start": orders["occurred_at"].min().strftime("%Y-%m-%d"),
            "date_end": orders["occurred_at"].max().strftime("%Y-%m-%d"),
            "total_revenue_usd": round(float(orders["total_amt_usd"].sum()), 2),
            "avg_order_usd": round(float(orders["total_amt_usd"].mean()), 2),
            "max_order_usd": round(float(orders["total_amt_usd"].max()), 2),
        },
        "split": {
            "strategy": "chronological_80_10_10",
            "train_rows": int(len(orders_train)),
            "val_rows": int(len(orders_val)),
            "test_rows": int(len(orders_test)),
            "train_range": [
                orders_train["occurred_at"].min().strftime("%Y-%m-%d"),
                cutoff_train.strftime("%Y-%m-%d"),
            ],
            "val_range": [
                orders_val["occurred_at"].min().strftime("%Y-%m-%d"),
                cutoff_val.strftime("%Y-%m-%d"),
            ],
            "test_range": [
                orders_test["occurred_at"].min().strftime("%Y-%m-%d"),
                cutoff_test.strftime("%Y-%m-%d"),
            ],
        },
        "features": ORDER_FEATURES,
        "region_map": region_map,
        "channel_map": channel_map,
        "region_defaults": compute_region_defaults(train_merged),
        "feature_means": {k: round(float(v), 4) for k, v in train_means.items()},
        "order_models": {
            "gradient_boosting": {
                "label": "Gradient Boosting",
                "file": "models/gradient_boosting.pkl",
                "params": {
                    "n_estimators": 150,
                    "max_depth": 4,
                    "learning_rate": 0.08,
                    "subsample": 0.9,
                    "random_state": 42,
                },
                "metrics": {
                    "train": compute_metrics(y_train, gb_preds_train),
                    "val": compute_metrics(y_val, gb_preds_val),
                    "test": compute_metrics(y_test, gb_preds_test),
                },
                "feature_importance": _feature_importance_records(gb_model, ORDER_FEATURES),
            },
            "random_forest": {
                "label": "Random Forest",
                "file": "models/random_forest.pkl",
                "params": {
                    "n_estimators": 200,
                    "max_depth": 12,
                    "random_state": 42,
                },
                "metrics": {
                    "train": compute_metrics(y_train, rf_preds_train),
                    "val": compute_metrics(y_val, rf_preds_val),
                    "test": compute_metrics(y_test, rf_preds_test),
                },
                "feature_importance": _feature_importance_records(rf_model, ORDER_FEATURES),
            },
        },
        "test_predictions": test_predictions,
        "monthly_forecasting": {
            **monthly_meta,
            "files": {
                "gradient_boosting": "models/other_models/monthly_gradient_boosting.pkl",
                "random_forest": "models/other_models/monthly_random_forest.pkl",
                "trend_model": "models/other_models/monthly_trend_ridge.pkl",
            },
            "last_date": monthly_bundle["last_date"],
            "last_t": monthly_bundle["last_t"],
            "last_residuals": monthly_bundle["last_residuals"],
        },
    }

    metadata_path = models_dir / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def load_trained_artifacts(
    models_dir: Path = MODELS_DIR,
    data_dir: Path = DATA_DIR,
    auto_retrain: bool = True,
) -> Dict[str, Any]:
    """Load saved models and metadata, auto-retraining on runtime version mismatch.

    Pickled scikit-learn/NumPy models can raise ModuleNotFoundError (e.g. NumPy 2.x
    `_core` loaded on NumPy 1.x) or version errors across environments. When
    `auto_retrain=True`, incompatible or missing artifacts are transparently rebuilt.
    """
    models_dir = Path(models_dir)
    other_dir = models_dir / "other_models"
    metadata_path = models_dir / "model_metadata.json"

    def _try_load() -> Dict[str, Any]:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        if metadata.get("sklearn_version") != sklearn.__version__:
            raise ValueError(
                f"scikit-learn mismatch: saved={metadata.get('sklearn_version')}, "
                f"runtime={sklearn.__version__}"
            )

        return {
            "metadata": metadata,
            "gradient_boosting": _load_pickle(models_dir / "gradient_boosting.pkl"),
            "random_forest": _load_pickle(models_dir / "random_forest.pkl"),
            "monthly_gradient_boosting": _load_pickle(other_dir / "monthly_gradient_boosting.pkl"),
            "monthly_random_forest": _load_pickle(other_dir / "monthly_random_forest.pkl"),
            "monthly_trend_ridge": _load_pickle(other_dir / "monthly_trend_ridge.pkl"),
        }

    try:
        return _try_load()
    except (
        FileNotFoundError,
        ModuleNotFoundError,
        ImportError,
        AttributeError,
        ValueError,
        pickle.UnpicklingError,
        EOFError,
    ) as exc:
        if not auto_retrain:
            raise exc
        train_and_save_all(data_dir=data_dir, models_dir=models_dir)
        return _try_load()


def predict_single_order(
    order_inputs: Dict[str, Any],
    artifacts: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict USD value for a single order using saved GB & RF models."""
    metadata = artifacts["metadata"]
    dt = pd.to_datetime(order_inputs["order_date"])
    std_qty = int(order_inputs["standard_qty"])
    gloss_qty = int(order_inputs["gloss_qty"])
    poster_qty = int(order_inputs["poster_qty"])
    total_qty = std_qty + gloss_qty + poster_qty

    row = pd.DataFrame(
        [
            {
                "occurred_at": dt,
                "standard_qty": std_qty,
                "gloss_qty": gloss_qty,
                "poster_qty": poster_qty,
                "total": total_qty,
                "web_event_count": float(order_inputs["web_event_count"]),
                "name_region_encoded": int(metadata["region_map"].get(order_inputs["region"], 0)),
                "primary_channel_encoded": int(metadata["channel_map"].get(order_inputs["channel"], 0)),
                "lat": float(order_inputs["lat"]),
                "long": float(order_inputs["long"]),
            }
        ]
    )
    row = add_date_features(row, "occurred_at")
    X = row[metadata["features"]]

    gb_pred = max(0.0, float(artifacts["gradient_boosting"].predict(X)[0]))
    rf_pred = max(0.0, float(artifacts["random_forest"].predict(X)[0]))
    ensemble_pred = (gb_pred + rf_pred) / 2.0
    exact_formula = (
        std_qty * UNIT_PRICES["standard_qty"]
        + gloss_qty * UNIT_PRICES["gloss_qty"]
        + poster_qty * UNIT_PRICES["poster_qty"]
    )

    return {
        "gradient_boosting": round(gb_pred, 2),
        "random_forest": round(rf_pred, 2),
        "ensemble": round(ensemble_pred, 2),
        "exact_price_formula": round(exact_formula, 2),
        "total_qty": total_qty,
    }


def forecast_future_months(
    artifacts: Dict[str, Any],
    horizon: int = 6,
) -> pd.DataFrame:
    """Recursively forecast future monthly revenue for `horizon` months."""
    mf = artifacts["metadata"]["monthly_forecasting"]
    trend_model = artifacts["monthly_trend_ridge"]
    gb_model = artifacts["monthly_gradient_boosting"]
    rf_model = artifacts["monthly_random_forest"]

    last_date = pd.Timestamp(mf["last_date"])
    last_t = int(mf["last_t"])
    gb_buf = list(mf["last_residuals"])
    rf_buf = list(mf["last_residuals"])

    # Use residual RMSE from holdout for an indicative uncertainty band
    ens_rmse = float(mf["holdout_evaluation"]["ensemble"]["rmse"])

    rows = []
    for step in range(1, horizon + 1):
        future_date = last_date + pd.DateOffset(months=step)
        t_val = last_t + step
        month_num = int(future_date.month)
        quarter = int((month_num - 1) // 3 + 1)
        trend_log = float(_predict_trend_with_tangent(trend_model, last_t, np.array([t_val]))[0])

        def _make_x(buf: List[float]) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {
                        "month_num": month_num,
                        "quarter": quarter,
                        "month_sin": float(np.sin(2.0 * np.pi * month_num / 12.0)),
                        "month_cos": float(np.cos(2.0 * np.pi * month_num / 12.0)),
                        "lag_1": buf[-1],
                        "lag_2": buf[-2],
                        "lag_3": buf[-3],
                        "roll_mean_3": float(np.mean(buf[-3:])),
                        "roll_std_3": float(np.std(buf[-3:], ddof=1)),
                    }
                ]
            )

        gb_res = float(gb_model.predict(_make_x(gb_buf)[MONTHLY_FEATURES])[0])
        rf_res = float(rf_model.predict(_make_x(rf_buf)[MONTHLY_FEATURES])[0])
        gb_buf.append(gb_res)
        rf_buf.append(rf_res)

        gb_usd = max(0.0, float(np.expm1(trend_log + gb_res)))
        rf_usd = max(0.0, float(np.expm1(trend_log + rf_res)))
        ens_usd = (gb_usd + rf_usd) / 2.0
        trend_usd = max(0.0, float(np.expm1(trend_log)))

        band = ens_rmse * np.sqrt(step / 3.0)
        rows.append(
            {
                "date": future_date,
                "gradient_boosting": round(gb_usd, 2),
                "random_forest": round(rf_usd, 2),
                "ensemble": round(ens_usd, 2),
                "trend_baseline": round(trend_usd, 2),
                "lower_bound": round(max(0.0, ens_usd - band), 2),
                "upper_bound": round(ens_usd + band, 2),
            }
        )

    return pd.DataFrame(rows)
