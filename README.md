# Demand Forecasting and Inventory Optimization

## Business Problem
When should a company reorder a product, and how much should it order? This project forecasts daily demand for one product (P1) and turns the forecast into a safety stock, a reorder point and an order quantity.

## Data
`demand_inventory.csv`: 62 days of demand and stock for one product (1 June to 1 August 2023). There are no missing days. Stock is zero for the last 16 days. The file was restored from the values saved in the original notebook output.

## Approach
1. **Backtest:** train Holt-Winters and SARIMA on the first 48 days and score them on the last 14. A mean baseline shows whether the models add value.
2. **Forecast:** refit on all 62 days and forecast the next 14.
3. **Inventory policy:** calculate safety stock, reorder point and EOQ from the forecast and its backtest error.

The data has no cost or supplier information, so these are **my assumptions**: 7-day lead time, 95% service level, EUR 50 per order, EUR 2 holding cost per unit per year. You can change them in the app.

## Results

| Model (last 14 days) | MAE | MAPE | RMSE |
|---|---|---|---|
| Holt-Winters | 42.03 | 46.21% | 50.96 |
| SARIMA | 45.25 | 52.30% | 53.62 |
| Mean baseline | **40.36** | **42.55%** | **45.88** |

Holt-Winters beats SARIMA, but **neither model beats the mean baseline**. 62 days are not enough to find a useful trend or weekly pattern here.

| Inventory policy (from the Holt-Winters forecast) | Value |
|---|---|
| Average forecast demand | 120.6 units per day |
| Safety stock | 222 units |
| Reorder point | 1,066 units |
| EOQ | 1,483 units (about every 12 days) |

## Business Takeaway
- Use the forecast for the average demand level, not for single days.
- Stock fell below this reorder point on 9 July and ran out on 17 July. An order placed at that point would have had 8 days to arrive, against the assumed 7-day lead time. This is a look back, because the policy was calculated with the full data.
- 1,958 units were demanded on days with zero stock.

## Source and My Additions
**From the tutorial:** the project idea and dataset come from Aman Kharwal's "Demand Forecasting and Inventory Optimization using Python" on [thecleverprogrammer.com](https://thecleverprogrammer.com/).

**Added on top:**
- a 14-day backtest that compares the forecasts with a mean baseline
- a safety stock based on the forecast error measured in the backtest

## How to Run
```bash
pip install -r requirements.txt
jupyter lab Demand_Forecasting_and_Inventory_Optimization.ipynb
streamlit run app.py
```

## Tools
Python, pandas, statsmodels, SciPy, Matplotlib, Seaborn, Streamlit
