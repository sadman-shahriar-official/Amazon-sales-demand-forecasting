# Sales Demand Forecasting

Forecast daily demand — total units sold per day — for an online retail
business, so a planner can order the right amount of stock: not so little
that sales are lost, and not so much that cash sits on shelves.

Ordering the wrong amount is expensive in both directions. Order too
little and sales are lost that can never be recovered; order too much
and cash sits in a warehouse. This project builds a daily demand forecast
on 50,000 orders over two years, compares simple baselines with four
machine-learning models, and turns the best forecast into an inventory
decision — how much safety stock to hold, and at what stock level to
reorder.

## Results

| Model | MAE | RMSE | MAPE | Bias | CV MAE |
| --- | --- | --- | --- | --- | --- |
| Naive (yesterday) | 25.25 | 30.20 | 12.50% | -1.14 | 32.16 |
| Seasonal naive (last week) | 27.91 | 34.43 | 13.82% | -1.38 | 33.36 |
| 7-day rolling mean | 20.78 | 24.72 | 10.34% | -1.12 | 24.37 |
| Overall mean | 19.66 | 23.45 | 10.15% | +5.56 | 22.24 |
| **Linear Regression** | **18.31** | **22.59** | **9.19%** | **+0.17** | 23.19 |
| Ridge Regression | 18.46 | 22.62 | 9.29% | +0.67 | 23.14 |
| Random Forest | 22.24 | 26.17 | 11.65% | +10.53 | 24.70 |
| XGBoost | 24.35 | 28.55 | 12.80% | +13.69 | 25.56 |

Test set: the last 56 days (6 November – 31 December 2023). CV MAE is the
mean MAE over five expanding-window folds, each testing on the next 28 days.

Linear Regression is the most accurate model on the test set. It beats the
naive "yesterday's sales" forecast (MAE 25.25) by 27% and the 7-day rolling
mean (MAE 20.78) by 12%, and its bias is almost zero (+0.17), so it neither
systematically over- nor under-forecasts. Ridge Regression is almost
identical (MAE 18.46).

Two things are worth saying plainly. First, the tree models lose and
over-forecast on the test set — Random Forest bias +10.53, XGBoost
+13.69 — because with almost no signal in the history, complex models
mostly fit noise. Second, on cross-validation the plain overall mean
(MAE 22.24) is about as good as Linear Regression (23.19). That is the
real story of this dataset: demand is hard to predict from its own
history, and the honest accuracy ceiling is around 9–12% MAPE.

![Actual vs forecast](reports/figures/actual_vs_forecast.png)

## What the data shows

- **Volume:** 149,970 units sold for $32,866,574 in revenue over 730 days.
  Daily demand averages 205.4 units, with a standard deviation of 27.4
  and a range of 127–282 units.
- **Trend:** there is none. Monthly totals are flat once the number of
  days in the month is taken into account.
- **Seasonality:** there is almost none. Friday averages 212.8 units
  against about 203–206 on other days, and autocorrelation is near zero
  (lag 1: -0.04, lag 7: 0.05). Yesterday's sales barely predict today's.
- **Mix:** the mix is almost perfectly even. Each of the 6 product
  categories is 16.5–17.0% of units sold, each of the 4 regions is
  about 25%, and each payment method is about 20%. Category and region
  do not drive total demand.
- **Discount:** discount does not drive quantity. The correlation between
  daily mean discount and daily units sold is 0.019, and at order level
  it is 0.001. Orders with no discount average 2.99 units; orders with
  21–30% discount average 2.98 units.
- **Price:** price does not drive quantity either (correlation -0.007).

![Daily demand](reports/figures/daily_demand.png)
![Monthly demand](reports/figures/monthly_demand.png)
![Demand by category](reports/figures/category_demand.png)

## From forecast to a decision

A forecast is not a decision. The planner needs to know how much stock
to hold against forecast error, so the error is priced: over-forecasting
leaves stock sitting, under-forecasting loses the sale. The costs used
here are illustrative and stated openly — they are not in the dataset:
$1 holding cost per unit per week, and $40 of lost margin per lost sale
(about 20% of the average selling price of roughly $200).

| Model | Avg daily cost | Overstock / day | Understock / day |
| --- | --- | --- | --- |
| Naive (yesterday) | $529.58 | 12.05 units | 13.20 units |
| 7-day rolling mean | $439.36 | 9.83 units | 10.95 units |
| Linear Regression | $364.07 | 9.24 units | 9.07 units |
| Overall mean | $283.81 | 12.61 units | 7.05 units |
| XGBoost | $216.00 | 19.02 units | 5.33 units |

XGBoost looks cheapest here even though it is the least accurate, and
that is exactly the trap: losing a sale costs $40 while holding a unit
costs about $0.14 a day, so a model that systematically over-forecasts
avoids the expensive mistake. The right response is not to pick a biased
model. It is to keep the unbiased forecast (Linear Regression, bias
+0.17) and add a safety stock on top, sized from the forecast error.

Safety stock, 7-day lead time, 95% service level, using the
cross-validated RMSE (the cautious choice, not the test RMSE):

| Forecast | Safety stock | Reorder point |
| --- | --- | --- |
| **Linear Regression** | **124 units** | **1,562 units** |
| Naive (yesterday) | 173 units | 1,611 units |

The better forecast cuts safety stock by 49 units for the same service
level. The 28-day forecast for 1–28 January 2024 totals 5,913 units,
about 211 per day — the quantity the planner should expect to need
over the next four weeks.

## Project structure

```
sales-demand-forecasting/
├── app.py                  # Streamlit web app (uses the trained model)
├── requirements.txt        # Pinned dependencies
├── data/
│   ├── README.md           # Dataset description and column definitions
│   └── raw/
│       └── amazon_sales_dataset.csv
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_model_training_and_evaluation.ipynb
├── src/
│   ├── config.py           # Paths, constants and cost assumptions
│   ├── preprocessing.py    # Daily series, lag and calendar features
│   ├── train.py            # Train, evaluate and forecast
│   └── predict.py          # Forecast the next 28 days
├── models/
│   └── linear_regression_model.joblib
└── reports/
    ├── metrics.json
    ├── forecast_28d.csv
    ├── test_predictions.csv
    ├── daily_series.csv
    └── figures/
        ├── daily_demand.png
        ├── monthly_demand.png
        ├── category_demand.png
        ├── actual_vs_forecast.png
        └── coefficients.png
```

## How to run

```bash
pip install -r requirements.txt
python -m src.train
```

This retrains all four models, regenerates the figures and metrics,
and saves the trained Linear Regression model to `models/`.

Forecast the next 28 days:

```bash
python -m src.predict
```

Run the web app:

```bash
streamlit run app.py
```

The app has four tabs: the 28-day forecast, data exploration, model
comparison, and an inventory plan where lead time and service level
can be changed and the reorder point updates.

## Method

1. **Exploratory analysis** — daily demand level and spread, trend and
   seasonality, demand by category, region and payment method, and
   whether discount or price drive quantity; missing values (none found)
   and missing dates (none found).
2. **Aggregation** — orders are summed by date into a daily series:
   units sold, revenue and order count. The target is total units sold
   per day.
3. **Feature engineering** — only past demand and the calendar are used,
   because at forecast time the future price, discount and order mix are
   unknown. Lags of 1, 2, 3, 7, 14 and 28 days; 7-, 14- and 28-day
   rolling means and standard deviations, each shifted by one day so the
   value being predicted is never used to build its own features; day of
   week, month, weekend flag, trend, and sine/cosine encodings of day of
   week and day of year.
4. **Modelling** — simple baselines first (naive, seasonal naive, 7-day
   rolling mean, overall mean), then Linear Regression, Ridge Regression,
   Random Forest and XGBoost. The test set is the last 56 days, and
   cross-validation uses five expanding windows, each testing on the next
   28 days. A random split would leak the future into the past.
5. **Evaluation** — MAE, RMSE and MAPE, plus bias (positive means
   over-forecasting), and the cost of being wrong in dollars per day.
6. **Forecasting** — the winning model is retrained on all data and
   forecasts the next 28 days recursively, feeding each predicted day
   back in as history for the next.

## Dataset

`amazon_sales_dataset.csv` — 50,000 orders, 13 columns, 1 January 2022
to 31 December 2023, 730 days with no missing dates. There are no missing
values and no duplicate orders. Place it in `data/raw/` (see
`data/README.md` for the column definitions).

## Limitations

- Demand in this file has almost no predictable pattern. The model can
  only use past demand and the calendar; it cannot see promotions, price
  changes, stockouts, holidays or marketing, because none of those are
  in the file. A stockout would also look like low demand in the data,
  and there is no stock column to separate the two.
- The $1 holding cost and $40 lost margin are assumptions. With a
  business's real costs the inventory ranking would change, and the
  safety stock should be recomputed.
- The forecast is for total daily demand only. It does not forecast by
  category or region, because the mix is even and the per-category
  series would be noisier.
- The 28-day forecast is recursive, so small errors feed into later
  days. It is a planning guide, not a promise.

## Future work

- Add the missing drivers: promotion calendar, price changes, holidays
  and stock availability, then test whether they lift accuracy above
  the 9–12% MAPE ceiling.
- Forecast by category with a single global model, and compare weekly
  forecasts, which should be steadier than daily ones.
- Add prediction intervals so the planner sees a range, not just one
  number, and track forecast error every week to know when to retrain.
