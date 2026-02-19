# train_models.py
import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
import pickle

IN_FILE = Path("data/processed/household_preprocessed.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def train_arima_for_room(df_room, order=(1,1,1), steps=24):
    # df_room: series indexed by datetime of Power_kWh aggregated per hour
    try:
        model = ARIMA(df_room, order=order)
        res = model.fit()
        forecast = res.get_forecast(steps=steps)
        pred = forecast.predicted_mean
        return res, pred
    except Exception as e:
        print("ARIMA train failed:", e)
        return None, None

def train_prophet_global(df, periods=24, freq='H'):
    # Prophet needs dataframe with ds,y
    df_prop = df[['Power_kWh']].resample('H').sum().reset_index().rename(columns={'datetime':'ds', 'Power_kWh':'y'})
    df_prop['ds'] = pd.to_datetime(df_prop['datetime'])
    df_prop = df_prop.rename(columns={'datetime':'ds'})  # ensure ds exists
    # if dataset small, Prophet may warn; still proceed
    m = Prophet(daily_seasonality=True, weekly_seasonality=True)
    m.fit(df_prop[['ds','y']])
    future = m.make_future_dataframe(periods=periods, freq=freq)
    forecast = m.predict(future)
    return m, forecast

def main():
    df = pd.read_csv(IN_FILE, parse_dates=['datetime'], index_col='datetime')
    # Example: train ARIMA for a single room (e.g., Living Room)
    room_name = "Living Room"
    df_room = df[df['Room']==room_name]['Power_kWh'].resample('H').sum().ffill()
    arima_model, arima_pred = train_arima_for_room(df_room, order=(1,1,1), steps=24)
    if arima_model:
        with open(MODEL_DIR / f"arima_{room_name.replace(' ','_')}.pkl", "wb") as f:
            pickle.dump(arima_model, f)
        arima_pred.to_csv(MODEL_DIR / f"arima_pred_{room_name.replace(' ','_')}.csv")

    # Train Prophet on aggregated household consumption (all rooms)
    df_all = df[['Power_kWh']].resample('H').sum().reset_index().rename(columns={'datetime':'ds','Power_kWh':'y'})
    m = Prophet(daily_seasonality=True, weekly_seasonality=True)
    m.fit(df_all)
    future = m.make_future_dataframe(periods=24, freq='H')
    forecast = m.predict(future)
    forecast.to_csv(MODEL_DIR / "prophet_forecast.csv", index=False)
    print("Models trained and forecasts generated (in models/).")

if __name__ == "__main__":
    main()
