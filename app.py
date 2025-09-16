import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.title("Demand Forecasting Dashboard")

uploaded_file = st.file_uploader("Upload your CSV file", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df['Date'] = pd.to_datetime(df['Date'])
    ts = df.set_index('Date')['Demand']

    future_steps = st.slider("Select forecast horizon (days)", 1, 30, 10)

    hw_model = ExponentialSmoothing(ts, trend="add", seasonal="add", seasonal_periods=7)
    hw_fit = hw_model.fit()
    forecast_hw = hw_fit.forecast(future_steps)

    sarima_model = SARIMAX(ts, order=(2,1,2), seasonal_order=(1,1,1,7))
    sarima_fit = sarima_model.fit(disp=False)
    forecast_sarima = sarima_fit.predict(len(ts), len(ts)+future_steps-1)

    future_dates = pd.date_range(start=ts.index[-1]+pd.DateOffset(days=1), periods=future_steps, freq='D')
    forecast_hw = pd.Series(forecast_hw.values, index=future_dates)
    forecast_sarima = pd.Series(forecast_sarima.values, index=future_dates)

    st.subheader("Forecast Plot")
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(ts, label='Actual Demand', marker='o')
    ax.plot(forecast_hw, label='Holt-Winters Forecast', marker='x')
    ax.plot(forecast_sarima, label='SARIMA Forecast', marker='^')
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    ax.set_title("Demand Forecast Comparison")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Forecasted Demand")
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Holt-Winters": forecast_hw.values,
        "SARIMA": forecast_sarima.values
    })
    st.dataframe(forecast_df)


    with open("sarima_model.pkl", "wb") as f:
        pickle.dump(sarima_fit, f)
