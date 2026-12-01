"""Project settings for Sales Demand Forecasting."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw" / "amazon_sales_dataset.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"

RANDOM_STATE = 42

# Forecast target: total units sold per day.
TARGET = "quantity_sold"

# Last 56 days are held out as the test set. Everything before that is training.
TEST_DAYS = 56

# Rolling-origin cross-validation: 5 folds, each testing on the next 28 days.
CV_FOLDS = 5
CV_TEST_DAYS = 28

# How far ahead the final forecast looks.
FORECAST_HORIZON_DAYS = 28

# Lag and rolling-window features. All are built from past values only, so
# no information from the future can leak into a forecast.
LAGS = [1, 2, 3, 7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]

# Inventory assumptions. These are illustrative, stated openly in the README:
# they are not in the dataset. A real planner would replace them with the
# business's own costs.
LEAD_TIME_DAYS = 7
SERVICE_LEVEL_Z = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
HOLDING_COST_PER_UNIT_PER_WEEK = 1.0
LOST_MARGIN_PER_UNIT = 40.0
