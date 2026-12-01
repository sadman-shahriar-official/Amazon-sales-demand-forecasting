"""Load the order data and turn it into a daily demand series with features.

The raw file is one row per order. The forecasting target is the total number
of units sold each day, so the first step is to aggregate orders by date.
Features are then built only from past demand and the calendar, because at
forecast time the future price, discount and order mix are not known yet.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import LAGS, ROLLING_WINDOWS

FEATURES = (
    [f"lag_{lag}" for lag in LAGS]
    + [f"rolling_mean_{window}" for window in ROLLING_WINDOWS]
    + [f"rolling_std_{window}" for window in ROLLING_WINDOWS]
    + [
        "day_of_week",
        "month",
        "is_weekend",
        "trend",
        "sin_day_of_week",
        "cos_day_of_week",
        "sin_day_of_year",
        "cos_day_of_year",
    ]
)


def load_orders(path):
    """Read the raw order file and parse the order date."""
    orders = pd.read_csv(path, parse_dates=["order_date"])
    return orders


def build_daily_series(orders):
    """Aggregate orders into one row per day: units sold, revenue, orders."""
    daily = (
        orders.groupby("order_date")
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            total_revenue=("total_revenue", "sum"),
            orders=("order_id", "count"),
            mean_price=("price", "mean"),
            mean_discount=("discount_percent", "mean"),
        )
        .sort_index()
    )
    daily.index.name = "date"
    # Fill any missing calendar dates with zero demand so lags stay aligned.
    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_index, fill_value=0)
    daily.index.name = "date"
    return daily


def add_calendar_features(daily):
    """Add calendar features that are known in advance for any future date."""
    daily = daily.copy()
    daily["day_of_week"] = daily.index.dayofweek
    daily["month"] = daily.index.month
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["trend"] = np.arange(len(daily))
    daily["sin_day_of_week"] = np.sin(2 * np.pi * daily["day_of_week"] / 7)
    daily["cos_day_of_week"] = np.cos(2 * np.pi * daily["day_of_week"] / 7)
    daily["sin_day_of_year"] = np.sin(2 * np.pi * daily.index.dayofyear / 365.25)
    daily["cos_day_of_year"] = np.cos(2 * np.pi * daily.index.dayofyear / 365.25)
    return daily


def add_lag_features(daily):
    """Add lag and rolling features, each shifted by one day so the value
    being predicted is never used to build its own features."""
    daily = daily.copy()
    for lag in LAGS:
        daily[f"lag_{lag}"] = daily["quantity_sold"].shift(lag)
    past = daily["quantity_sold"].shift(1)
    for window in ROLLING_WINDOWS:
        daily[f"rolling_mean_{window}"] = past.rolling(window).mean()
        daily[f"rolling_std_{window}"] = past.rolling(window).std()
    return daily


def make_model_frame(daily):
    """Return the daily series with calendar and lag features, dropping the
    first rows that do not have a full 28 days of history yet."""
    framed = add_calendar_features(daily)
    framed = add_lag_features(framed)
    return framed.dropna()
