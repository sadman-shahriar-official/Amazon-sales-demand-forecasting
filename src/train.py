"""Train and compare demand forecasting models, then forecast 28 days ahead.

Evaluation is time-based, never random: the last 56 days are the test set,
and cross-validation uses five expanding windows that each test on the next
28 days. Baselines come first, because a model that cannot beat "yesterday's
sales" or "the average week" has not earned its complexity.

Run from the project root:  python -m src.train
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

# Non-interactive backend only when this file is run as a script. When it is
# imported (for example by a notebook) the default backend stays, so charts
# still display.
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    CV_FOLDS,
    CV_TEST_DAYS,
    FORECAST_HORIZON_DAYS,
    HOLDING_COST_PER_UNIT_PER_WEEK,
    LEAD_TIME_DAYS,
    LOST_MARGIN_PER_UNIT,
    MODELS,
    RANDOM_STATE,
    REPORTS,
    DATA_RAW,
    TEST_DAYS,
)
from predict import forecast_next_days
from preprocessing import FEATURES, build_daily_series, load_orders, make_model_frame


def make_models():
    """The four machine-learning models, kept deliberately simple."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def baseline_predictions(frame, train_mean):
    """Simple forecasts that use no machine learning at all."""
    return {
        "Naive (yesterday)": frame["lag_1"],
        "Seasonal naive (last week)": frame["lag_7"],
        "7-day rolling mean": frame["rolling_mean_7"],
        "Overall mean": pd.Series(train_mean, index=frame.index),
    }


def score(actual, predicted):
    """Standard forecasting errors, plus bias (positive = over-forecasting)."""
    predicted = pd.Series(predicted, index=actual.index)
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 2),
        "mape": round(float(mean_absolute_percentage_error(actual, predicted) * 100), 2),
        "bias": round(float(np.mean(predicted - actual)), 2),
    }


def inventory_cost(actual, predicted):
    """Average daily cost of forecast error on the test set.

    Over-forecasting leaves stock sitting: holding cost per unit per week,
    spread over seven days. Under-forecasting loses the sale: lost margin
    per unit. Both costs are illustrative assumptions, stated in config.py.
    """
    over = np.maximum(predicted - actual, 0)
    under = np.maximum(actual - predicted, 0)
    daily_cost = over * (HOLDING_COST_PER_UNIT_PER_WEEK / 7) + under * LOST_MARGIN_PER_UNIT
    return {
        "avg_daily_cost": round(float(daily_cost.mean()), 2),
        "total_cost_56_days": round(float(daily_cost.sum()), 2),
        "avg_overstock_units": round(float(over.mean()), 2),
        "avg_understock_units": round(float(under.mean()), 2),
    }


def rolling_cv(frame):
    """Five expanding-window folds, each testing on the next 28 days."""
    cv_scores = {}
    all_methods = {}
    for name in [
        "Naive (yesterday)",
        "Seasonal naive (last week)",
        "7-day rolling mean",
        "Overall mean",
        *make_models().keys(),
    ]:
        all_methods[name] = {"mae": [], "rmse": [], "mape": []}

    for fold in range(CV_FOLDS):
        end = len(frame) - (CV_FOLDS - fold) * CV_TEST_DAYS
        train = frame.iloc[: end - CV_TEST_DAYS]
        test = frame.iloc[end - CV_TEST_DAYS : end]
        for name, pred in baseline_predictions(test, train["quantity_sold"].mean()).items():
            result = score(test["quantity_sold"], pred)
            for metric in ("mae", "rmse", "mape"):
                all_methods[name][metric].append(result[metric])
        for name, model in make_models().items():
            model.fit(train[FEATURES], train["quantity_sold"])
            result = score(test["quantity_sold"], model.predict(test[FEATURES]))
            for metric in ("mae", "rmse", "mape"):
                all_methods[name][metric].append(result[metric])

    for name, values in all_methods.items():
        cv_scores[name] = {
            metric: round(float(np.mean(scores)), 2) for metric, scores in values.items()
        }
        cv_scores[name]["mae_std"] = round(float(np.std(values["mae"])), 2)
    return cv_scores


def save_figures(orders, daily, frame, test, test_predictions, linear_model):
    """Charts used by the README and the app."""
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use("ggplot")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily.index, daily["quantity_sold"], alpha=0.4, label="Daily units sold")
    ax.plot(
        daily.index,
        daily["quantity_sold"].rolling(7).mean(),
        label="7-day average",
        linewidth=2,
    )
    ax.set_title("Daily demand, 2022-2023")
    ax.set_ylabel("Units sold per day")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "daily_demand.png", dpi=150)
    plt.close(fig)

    monthly = daily["quantity_sold"].resample("ME").sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(monthly.index.strftime("%Y-%m"), monthly.values)
    ax.set_title("Units sold per month")
    ax.set_ylabel("Units")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures / "monthly_demand.png", dpi=150)
    plt.close(fig)

    by_category = orders.groupby("product_category")["quantity_sold"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(by_category.index, by_category.values)
    ax.set_title("Units sold by product category (2 years)")
    ax.set_xlabel("Units")
    fig.tight_layout()
    fig.savefig(figures / "category_demand.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test.index, test["quantity_sold"], label="Actual", linewidth=2)
    ax.plot(
        test.index,
        test_predictions["Linear Regression"],
        label="Linear Regression forecast",
        linewidth=2,
    )
    ax.plot(test.index, test_predictions["Naive (yesterday)"], label="Naive forecast", alpha=0.7)
    ax.set_title("Test set: actual demand vs forecast (last 56 days)")
    ax.set_ylabel("Units sold per day")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "actual_vs_forecast.png", dpi=150)
    plt.close(fig)

    coefficients = pd.Series(linear_model.coef_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coefficients.index, coefficients.values)
    ax.set_title("Linear Regression coefficients")
    ax.set_xlabel("Effect on predicted units per day")
    fig.tight_layout()
    fig.savefig(figures / "coefficients.png", dpi=150)
    plt.close(fig)


def main():
    orders = load_orders(DATA_RAW)
    daily = build_daily_series(orders)
    frame = make_model_frame(daily)

    train = frame.iloc[:-TEST_DAYS]
    test = frame.iloc[-TEST_DAYS:]
    train_mean = train["quantity_sold"].mean()

    # --- Test-set comparison: baselines first, then machine learning. ---
    test_predictions = pd.DataFrame({"actual": test["quantity_sold"]})
    test_metrics = {}
    for name, pred in baseline_predictions(test, train_mean).items():
        test_predictions[name] = pred
        test_metrics[name] = score(test["quantity_sold"], pred)
    for name, model in make_models().items():
        model.fit(train[FEATURES], train["quantity_sold"])
        prediction = model.predict(test[FEATURES])
        test_predictions[name] = prediction
        test_metrics[name] = score(test["quantity_sold"], prediction)

    # --- Rolling-origin cross-validation. ---
    cv_metrics = rolling_cv(frame)

    # --- Business impact on the test set: cost of being wrong. ---
    costs = {
        name: inventory_cost(test["quantity_sold"], test_predictions[name])
        for name in test_predictions.columns
        if name != "actual"
    }

    # --- Safety stock for a 7-day lead time at 95% service level. ---
    # Uses the cross-validated RMSE, the cautious choice, not the test RMSE.
    z_95 = 1.65
    best_name = "Linear Regression"
    safety_stock = {
        "best_model": round(z_95 * cv_metrics[best_name]["rmse"] * np.sqrt(LEAD_TIME_DAYS), 0),
        "naive": round(z_95 * cv_metrics["Naive (yesterday)"]["rmse"] * np.sqrt(LEAD_TIME_DAYS), 0),
    }
    mean_daily_demand = round(float(daily["quantity_sold"].mean()), 1)
    safety_stock["reorder_point_best"] = round(
        mean_daily_demand * LEAD_TIME_DAYS + safety_stock["best_model"], 0
    )
    safety_stock["reorder_point_naive"] = round(
        mean_daily_demand * LEAD_TIME_DAYS + safety_stock["naive"], 0
    )

    # --- Final model: retrain the winner on all data and forecast ahead. ---
    final_model = LinearRegression()
    final_model.fit(frame[FEATURES], frame["quantity_sold"])
    joblib.dump(final_model, MODELS / "linear_regression_model.joblib")
    forecast = forecast_next_days(daily, FORECAST_HORIZON_DAYS, model=final_model)
    forecast.to_csv(REPORTS / "forecast_28d.csv")

    # --- Save everything the README and the app need. ---
    daily.to_csv(REPORTS / "daily_series.csv")
    test_predictions.to_csv(REPORTS / "test_predictions.csv")
    save_figures(orders, daily, frame, test, test_predictions, final_model)

    metrics = {
        "dataset": {
            "orders": int(len(orders)),
            "first_date": str(daily.index.min().date()),
            "last_date": str(daily.index.max().date()),
            "days": int(len(daily)),
            "total_units_sold": int(orders["quantity_sold"].sum()),
            "total_revenue": round(float(orders["total_revenue"].sum()), 2),
            "mean_daily_units": mean_daily_demand,
            "std_daily_units": round(float(daily["quantity_sold"].std()), 2),
            "missing_values": int(orders.isna().sum().sum()),
            "duplicate_orders": int(orders.duplicated().sum()),
        },
        "test_days": TEST_DAYS,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "inventory_cost_test": costs,
        "safety_stock_7d_lead_95pct": safety_stock,
        "forecast_28d_total_units": int(forecast["forecast_quantity"].sum()),
        "forecast_28d_mean_daily": round(float(forecast["forecast_quantity"].mean()), 1),
        "forecast_start": str(forecast.index.min().date()),
        "forecast_end": str(forecast.index.max().date()),
        "best_model": best_name,
        "linear_coefficients": {
            name: round(float(value), 3)
            for name, value in zip(FEATURES, final_model.coef_)
        },
    }
    with open(REPORTS / "metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
