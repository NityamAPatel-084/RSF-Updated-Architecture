"""Data loading, cleaning, merging, and feature engineering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OTHER_MODELS_DIR = MODELS_DIR / "other_models"

ORDER_FEATURES = [
    "day",
    "month",
    "year",
    "dayofweek",
    "quarter",
    "week",
    "is_weekend",
    "standard_qty",
    "gloss_qty",
    "poster_qty",
    "total",
    "web_event_count",
    "name_region_encoded",
    "primary_channel_encoded",
    "lat",
    "long",
]

MONTHLY_FEATURES = [
    "month_num",
    "quarter",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "roll_mean_3",
    "roll_std_3",
]

UNIT_PRICES = {
    "standard_qty": 4.99,
    "gloss_qty": 7.49,
    "poster_qty": 8.12,
}


def load_raw_data(data_dir: Path = DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load all five raw CSV datasets from `data_dir` and parse timestamps."""
    data_dir = Path(data_dir)
    orders = pd.read_csv(data_dir / "orders.csv")
    accounts = pd.read_csv(data_dir / "accounts.csv")
    sales_reps = pd.read_csv(data_dir / "sales_reps.csv")
    region = pd.read_csv(data_dir / "region.csv")
    web_events = pd.read_csv(data_dir / "web_events.csv")

    orders["occurred_at"] = pd.to_datetime(orders["occurred_at"])
    web_events["occurred_at"] = pd.to_datetime(web_events["occurred_at"])

    orders = orders.sort_values("occurred_at").reset_index(drop=True)
    web_events = web_events.sort_values("occurred_at").reset_index(drop=True)

    return {
        "orders": orders,
        "accounts": accounts,
        "sales_reps": sales_reps,
        "region": region,
        "web_events": web_events,
    }


def split_orders_chronologically(
    orders: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split sorted orders strictly by time into train, validation, and test sets."""
    ordered = orders.sort_values("occurred_at").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df


def add_date_features(df: pd.DataFrame, date_col: str = "occurred_at") -> pd.DataFrame:
    """Add calendar features derived from a datetime column."""
    out = df.copy()
    dt = pd.to_datetime(out[date_col])
    out["day"] = dt.dt.day
    out["month"] = dt.dt.month
    out["year"] = dt.dt.year
    out["dayofweek"] = dt.dt.dayofweek
    out["quarter"] = dt.dt.quarter
    out["week"] = dt.dt.isocalendar().week.astype(int)
    out["is_weekend"] = out["dayofweek"].isin([5, 6]).astype(int)
    return out


def aggregate_web_events(
    web_events: pd.DataFrame,
    cutoff: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Aggregate web event count and primary channel per account up to `cutoff`."""
    events = web_events if cutoff is None else web_events[web_events["occurred_at"] <= cutoff]
    if events.empty:
        return pd.DataFrame(columns=["account_id", "web_event_count", "primary_channel"])

    agg = (
        events.groupby("account_id", as_index=False)
        .agg(
            web_event_count=("id", "count"),
            primary_channel=(
                "channel",
                lambda s: s.mode().iloc[0] if not s.mode().empty else "direct",
            ),
        )
    )
    return agg


def build_order_features(
    orders: pd.DataFrame,
    accounts: pd.DataFrame,
    sales_reps: pd.DataFrame,
    region: pd.DataFrame,
    web_events: pd.DataFrame,
    web_cutoff: Optional[pd.Timestamp] = None,
    region_map: Optional[Dict[str, int]] = None,
    channel_map: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    """Merge relational tables using LEFT joins and build order-level ML features.

    Lookup tables (`accounts`, `sales_reps`, `region`) are kept intact so no
    orders lose their region/account metadata across splits. Passing `web_cutoff`
    restricts web event aggregation to timestamps <= `web_cutoff` to prevent leakage.
    """
    df = add_date_features(orders, "occurred_at")
    web_agg = aggregate_web_events(web_events, cutoff=web_cutoff)

    df = (
        df.merge(
            accounts[["id", "name", "lat", "long", "sales_rep_id"]].rename(
                columns={"id": "acc_id", "name": "account_name"}
            ),
            left_on="account_id",
            right_on="acc_id",
            how="left",
        )
        .merge(
            sales_reps[["id", "name", "region_id"]].rename(
                columns={"id": "rep_id", "name": "sales_rep_name"}
            ),
            left_on="sales_rep_id",
            right_on="rep_id",
            how="left",
        )
        .merge(
            region[["id", "name"]].rename(columns={"id": "reg_id", "name": "name_region"}),
            left_on="region_id",
            right_on="reg_id",
            how="left",
        )
        .merge(web_agg, on="account_id", how="left")
    )

    df["web_event_count"] = df["web_event_count"].fillna(0).astype(float)
    df["primary_channel"] = df["primary_channel"].fillna("direct").astype(str)
    df["name_region"] = df["name_region"].fillna("Unknown").astype(str)

    if region_map is None:
        region_map = {name: idx for idx, name in enumerate(sorted(region["name"].astype(str).unique()))}
    if channel_map is None:
        channel_map = {ch: idx for idx, ch in enumerate(sorted(web_events["channel"].astype(str).unique()))}

    df["name_region_encoded"] = df["name_region"].map(region_map).fillna(0).astype(int)
    df["primary_channel_encoded"] = df["primary_channel"].map(channel_map).fillna(0).astype(int)

    # Ensure total quantity matches sum if missing/custom
    if "total" not in df.columns:
        df["total"] = df["standard_qty"] + df["gloss_qty"] + df["poster_qty"]

    return df, region_map, channel_map


def compute_region_defaults(merged_train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute average coordinates and web event count per region for UI defaults."""
    defaults: Dict[str, Dict[str, float]] = {}
    for region_name, grp in merged_train.groupby("name_region"):
        defaults[str(region_name)] = {
            "lat": round(float(grp["lat"].mean()), 4),
            "long": round(float(grp["long"].mean()), 4),
            "web_event_count": round(float(grp["web_event_count"].median()), 1),
        }
    return defaults


def build_monthly_series(
    orders: pd.DataFrame,
    exclude_partial_last_month: bool = True,
) -> pd.DataFrame:
    """Aggregate orders to monthly revenue, order count, and total quantity."""
    df = orders.copy()
    df["occurred_at"] = pd.to_datetime(df["occurred_at"])
    monthly = (
        df.set_index("occurred_at")
        .resample("MS")
        .agg(
            total_amt_usd=("total_amt_usd", "sum"),
            order_count=("id", "count"),
            total_qty=("total", "sum"),
        )
        .reset_index()
        .rename(columns={"occurred_at": "date"})
    )

    if exclude_partial_last_month and len(monthly) > 1:
        max_date = df["occurred_at"].max()
        last_month_start = monthly["date"].iloc[-1]
        days_in_last_month = (max_date - last_month_start).days + 1
        if days_in_last_month < 25:
            monthly = monthly.iloc[:-1].reset_index(drop=True)

    monthly["t"] = np.arange(len(monthly), dtype=int)
    return monthly


def add_monthly_lag_features(monthly_df: pd.DataFrame, target_col: str = "residual") -> pd.DataFrame:
    """Create seasonal and lagged features for monthly forecasting."""
    out = monthly_df.copy()
    out["month_num"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["month_sin"] = np.sin(2.0 * np.pi * out["month_num"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month_num"] / 12.0)
    out["lag_1"] = out[target_col].shift(1)
    out["lag_2"] = out[target_col].shift(2)
    out["lag_3"] = out[target_col].shift(3)
    out["roll_mean_3"] = out[target_col].shift(1).rolling(3).mean()
    out["roll_std_3"] = out[target_col].shift(1).rolling(3).std()
    return out
