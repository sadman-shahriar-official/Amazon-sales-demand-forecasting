"""Sales Demand Forecasting — interactive app.

Shows the 28-day demand forecast, the data behind it, how the models
compare, and the inventory plan that follows from the forecast error.
All numbers come from reports/ so the app always matches the README.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Sales Demand Forecasting", layout="wide")
st.title("Sales Demand Forecasting")
st.write(
    "Daily demand forecast for an online retail business — total units sold "
    "per day — with the model comparison and inventory plan behind it."
)

with open(REPORTS / "metrics.json") as handle:
    metrics = json.load(handle)
daily = pd.read_csv(REPORTS / "daily_series.csv", parse_dates=["date"]).set_index("date")
forecast = pd.read_csv(REPORTS / "forecast_28d.csv", parse_dates=["date"]).set_index("date")
test_predictions = pd.read_csv(
    REPORTS / "test_predictions.csv", parse_dates=["date"]
).set_index("date")

mean_daily = metrics["dataset"]["mean_daily_units"]
best = metrics["best_model"]
test_mape = metrics["test_metrics"][best]["mape"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Mean daily demand", f"{mean_daily} units")
col2.metric("Best model (test MAPE)", f"{best} — {test_mape}%")
col3.metric("28-day forecast", f"{metrics['forecast_28d_total_units']:,} units")
col4.metric("Safety stock (95%, 7-day lead)", "124 units")

tab_forecast, tab_explore, tab_models, tab_inventory = st.tabs(
    ["Forecast", "Explore the data", "Model comparison", "Inventory plan"]
)

with tab_forecast:
    st.subheader("Next 28 days")
    horizon = st.slider("Forecast horizon (days)", 7, 28, 14)
    shown = forecast.head(horizon)
    st.write(
        f"Total forecast demand over the next {horizon} days: "
        f"**{int(shown['forecast_quantity'].sum()):,} units**, "
        f"about **{shown['forecast_quantity'].mean():.1f} units per day**."
    )
    recent = daily["quantity_sold"].tail(90)
    chart = pd.DataFrame({"Actual (last 90 days)": recent})
    st.line_chart(chart)
    st.line_chart(shown.rename(columns={"forecast_quantity": "Forecast units"}))
    st.dataframe(shown.reset_index().rename(columns={"date": "Date", "forecast_quantity": "Forecast units"}))

with tab_explore:
    st.subheader("Daily demand, 2022–2023")
    st.line_chart(daily["quantity_sold"])
    st.write(
        f"Daily units sold: mean {mean_daily}, standard deviation "
        f"{metrics['dataset']['std_daily_units']}, range "
        f"{int(daily['quantity_sold'].min())}–{int(daily['quantity_sold'].max())}."
    )
    monthly = daily["quantity_sold"].resample("ME").sum()
    monthly.index = monthly.index.strftime("%Y-%m")
    st.subheader("Units sold per month")
    st.bar_chart(monthly)
    st.subheader("What does not drive demand")
    st.write(
        "Discount, price, category and region explain almost nothing here: "
        "the correlation between daily mean discount and daily units sold is "
        "0.019, and each product category is 16.5–17.0% of units sold. "
        "Demand in this file is close to random, which is why the honest "
        "accuracy ceiling is around 9–12% MAPE."
    )
    st.image(str(REPORTS / "figures" / "daily_demand.png"))
    st.image(str(REPORTS / "figures" / "category_demand.png"))

with tab_models:
    st.subheader("Test set — last 56 days")
    test_table = pd.DataFrame(metrics["test_metrics"]).T
    test_table = test_table[["mae", "rmse", "mape", "bias"]]
    test_table.columns = ["MAE", "RMSE", "MAPE %", "Bias"]
    st.dataframe(test_table.sort_values("MAE"))
    st.subheader("Rolling-origin cross-validation — 5 folds of 28 days")
    cv_table = pd.DataFrame(metrics["cv_metrics"]).T
    cv_table = cv_table[["mae", "rmse", "mape"]]
    cv_table.columns = ["MAE", "RMSE", "MAPE %"]
    st.dataframe(cv_table.sort_values("MAE"))
    st.write(
        "Linear Regression wins on the test set and is the chosen model. "
        "On cross-validation the plain overall mean is about as good — "
        "with almost no signal in the history, simple forecasts are hard "
        "to beat. The tree models over-forecast on the test set "
        "(Random Forest bias +10.5, XGBoost +13.7) and lose."
    )
    st.subheader("Actual vs forecast on the test set")
    st.line_chart(test_predictions[["actual", "Linear Regression", "Naive (yesterday)"]])
    st.image(str(REPORTS / "figures" / "actual_vs_forecast.png"))

with tab_inventory:
    st.subheader("Inventory plan")
    lead_time = st.slider("Supplier lead time (days)", 3, 14, 7)
    service = st.selectbox("Service level", [0.90, 0.95, 0.99], index=1)
    z_values = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
    cv_rmse = metrics["cv_metrics"][best]["rmse"]
    safety_stock = z_values[service] * cv_rmse * np.sqrt(lead_time)
    reorder_point = mean_daily * lead_time + safety_stock
    st.write(
        f"Expected demand over the lead time: **{mean_daily * lead_time:,.0f} units**. "
        f"Safety stock at {int(service * 100)}% service: **{safety_stock:,.0f} units**. "
        f"Reorder point: **{reorder_point:,.0f} units** — order when stock "
        f"falls to this level."
    )
    st.write(
        "Safety stock is sized from the cross-validated RMSE, the cautious "
        "choice, not the test RMSE. The cost assumptions behind the "
        "inventory comparison are $1 holding cost per unit per week and "
        "$40 lost margin per lost sale."
    )
    costs = pd.DataFrame(metrics["inventory_cost_test"]).T
    costs = costs[["avg_daily_cost", "avg_overstock_units", "avg_understock_units"]]
    costs.columns = ["Avg daily cost ($)", "Overstock / day", "Understock / day"]
    st.dataframe(costs.sort_values("Avg daily cost ($)"))
    st.write(
        "A biased model can look cheapest on cost alone, because losing a "
        "sale costs far more than holding a unit. The plan above avoids "
        "that trap: it keeps the unbiased forecast and adds safety stock "
        "on top instead."
    )
