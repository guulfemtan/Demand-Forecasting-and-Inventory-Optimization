import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from inventory import HOLDOUT_DAYS, MODELS, backtest, inventory_policy, load_demand

st.title("Demand Forecasting and Inventory Dashboard")

uploaded = st.file_uploader("Upload a CSV with Date and Demand columns (optional)", type="csv")
ts = load_demand(uploaded or "demand_inventory.csv")

st.sidebar.header("Assumptions")
lead_time = st.sidebar.number_input("Lead time (days)", 1, 60, 7)
service_level = st.sidebar.slider("Service level", 0.80, 0.99, 0.95)
order_cost = st.sidebar.number_input("Cost per order (EUR)", 1.0, value=50.0)
holding_cost = st.sidebar.number_input("Holding cost (EUR per unit per year)", 0.1, value=2.0)
horizon = st.sidebar.slider("Forecast horizon (days)", 7, 30, 14)

test, predictions, scores = backtest(ts)
best = scores.loc[list(MODELS), "MAE"].idxmin()

st.subheader(f"Backtest: last {HOLDOUT_DAYS} days")
st.dataframe(scores.round(2))
if scores["MAE"].idxmin() not in MODELS:
    st.warning("Neither model beats the simple mean baseline on this data.")

st.subheader("Forecast")
forecast = pd.DataFrame({name: f(ts, horizon) for name, f in MODELS.items()})
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ts, label="Actual demand")
for name in forecast:
    ax.plot(forecast[name], marker="o", label=name)
ax.set_ylabel("Units per day")
ax.legend()
st.pyplot(fig)

st.subheader(f"Inventory policy (based on {best})")
policy = inventory_policy(
    forecast[best].mean(), scores.loc[best, "RMSE"],
    lead_time, service_level, order_cost, holding_cost,
)
for column, (name, value) in zip(st.columns(4), policy.items()):
    column.metric(name, f"{value:,.1f}" if "Days" in name else f"{value:,.0f}")
