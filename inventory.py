"""Shared logic, so the notebook and the Streamlit app always show the same numbers."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

HOLDOUT_DAYS = 14


def load_demand(source):
    df = pd.read_csv(source, parse_dates=["Date"])
    return df.set_index("Date")["Demand"].asfreq("D").astype(float)


def holt_winters(train, steps):
    model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=7)
    return model.fit().forecast(steps)


def sarima(train, steps):
    model = SARIMAX(train, order=(2, 1, 2), seasonal_order=(1, 1, 1, 7))
    return model.fit(disp=False, maxiter=1000).forecast(steps)


def historical_mean(train, steps):
    index = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=steps)
    return pd.Series(train.mean(), index=index)


MODELS = {"Holt-Winters": holt_winters, "SARIMA": sarima}
BASELINE = {"Mean baseline": historical_mean}


def backtest(ts, holdout=HOLDOUT_DAYS):
    """Train on everything except the last `holdout` days, then score those days."""
    train, test = ts[:-holdout], ts[-holdout:]
    predictions = pd.DataFrame(
        {name: f(train, holdout) for name, f in {**MODELS, **BASELINE}.items()}
    )
    errors = predictions.rsub(test, axis=0)
    scores = pd.DataFrame({
        "MAE": errors.abs().mean(),
        "MAPE (%)": errors.abs().div(test, axis=0).mean() * 100,
        "RMSE": np.sqrt((errors ** 2).mean()),
    })
    return test, predictions, scores


def inventory_policy(daily_demand, daily_error, lead_time, service_level, order_cost, holding_cost):
    """daily_error: forecast RMSE from the backtest. holding_cost: per unit per year."""
    safety_stock = norm.ppf(service_level) * daily_error * np.sqrt(lead_time)
    reorder_point = daily_demand * lead_time + safety_stock
    eoq = np.sqrt(2 * daily_demand * 365 * order_cost / holding_cost)
    return {
        "Safety stock": safety_stock,
        "Reorder point": reorder_point,
        "EOQ": eoq,
        "Days between orders": eoq / daily_demand,
    }
