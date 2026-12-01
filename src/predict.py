"""Forecast the next days of demand, one day at a time.

Each predicted day is added to the history before the next day is forecast,
so lag and rolling features for later days use earlier predictions. This is
how a real planner would use the model: only past data and the calendar are
available at forecast time.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import numpy as np
import pandas as pd

from config import MODELS
from preprocessing import FEATURES, add_calendar_features, add_lag_features


def forecast_next_days(daily, horizon, model=None):
    """Forecast demand for the next `horizon` days after the last date in
    `daily`, a daily series with a `quantity_sold` column."""
    if model is None:
        model = joblib.load(MODELS / "linear_regression_model.joblib")

    history = daily[["quantity_sold"]].astype(float).copy()
    forecasts = []
    last_date = history.index.max()

    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        extended = history.copy()
        extended.loc[next_date] = np.nan
        framed = add_calendar_features(extended)
        framed = add_lag_features(framed)
        row = framed.loc[[next_date], FEATURES]
        prediction = float(model.predict(row)[0])
        prediction = max(prediction, 0.0)
        forecasts.append({"date": next_date, "forecast_quantity": round(prediction, 1)})
        history.loc[next_date] = prediction

    return pd.DataFrame(forecasts).set_index("date")


if __name__ == "__main__":
    from config import DATA_RAW, FORECAST_HORIZON_DAYS
    from preprocessing import build_daily_series, load_orders

    orders = load_orders(DATA_RAW)
    daily_series = build_daily_series(orders)
    next_forecast = forecast_next_days(daily_series, FORECAST_HORIZON_DAYS)
    print(next_forecast.to_string())
    print(f"\nTotal over {FORECAST_HORIZON_DAYS} days:",
          f"{int(next_forecast['forecast_quantity'].sum())} units")
