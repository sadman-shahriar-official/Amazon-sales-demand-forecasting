# Data

## Raw file

`amazon_sales_dataset.csv` — 50,000 orders, 13 columns, 1 January 2022 to
31 December 2023.

| Column | Meaning |
| --- | --- |
| order_id | Unique order number |
| order_date | Date the order was placed |
| product_id | Product identifier |
| product_category | Beauty, Books, Electronics, Fashion, Home & Kitchen, Sports |
| price | Listed price of the item |
| discount_percent | Discount applied, 0–30% |
| quantity_sold | Units sold in the order, 1–5 |
| customer_region | Asia, Europe, Middle East, North America |
| payment_method | Cash on Delivery, Credit Card, Debit Card, UPI, Wallet |
| rating | Product rating, 1–5 |
| review_count | Number of reviews for the product |
| discounted_price | Price after discount |
| total_revenue | discounted_price x quantity_sold |

## How the target is built

The forecasting target is total units sold per day, made by summing
`quantity_sold` by `order_date`. There are 730 days and no missing dates.
The daily series is saved in `reports/daily_series.csv`.

## Notes

- No missing values and no duplicate orders in the raw file.
- The file has no promotion calendar, no holiday flags, no stock levels
  and no price-change history. Those are the main things a richer forecast
  would need, and their absence is discussed in the README limitations.
