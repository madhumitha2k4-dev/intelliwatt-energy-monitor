# anomaly_detect.py
import pandas as pd
import numpy as np
from pathlib import Path

PREP = Path("data/processed/household_preprocessed.csv")
MODEL_DIR = Path("models")
OUT_ANOM = Path("data/alerts/detected_anomalies.csv")
OUT_ANOM.parent.mkdir(parents=True, exist_ok=True)

def load_prophet_prediction():
    # load the forecast (prophet_forecast.csv) created earlier
    f = pd.read_csv(MODEL_DIR / "prophet_forecast.csv", parse_dates=['ds'])
    f = f.set_index('ds')[['yhat']]
    return f

def detect_anomalies(df_hourly, pred_series, z_thresh=3.0, pct_thresh=0.3):
    # df_hourly: actual aggregated hourly series
    dfc = pd.DataFrame({'actual': df_hourly, 'predicted': pred_series.reindex(df_hourly.index).fillna(method='ffill')})
    dfc['resid'] = dfc['actual'] - dfc['predicted']
    dfc['resid_std'] = dfc['resid'].std()
    # Two rules: residual sigma rule and percent deviation
    dfc['anomaly_sigma'] = (dfc['resid'].abs() > z_thresh * dfc['resid_std'])
    dfc['pct_dev'] = (dfc['actual'] - dfc['predicted']) / (dfc['predicted'].replace(0, np.nan))
    dfc['anomaly_pct'] = dfc['pct_dev'].abs() > pct_thresh
    dfc['is_anomaly'] = dfc['anomaly_sigma'] | dfc['anomaly_pct']
    return dfc

def main():
    df = pd.read_csv(PREP, parse_dates=['datetime'], index_col='datetime')
    # aggregated hourly actuals
    hourly = df['Power_kWh'].resample('H').sum()
    pred = load_prophet_prediction()['yhat']
    pred.index = pd.to_datetime(pred.index) if pred.index.dtype == object else pred.index
    # Prophet forecast 'yhat' may have dates beyond actuals - reindex
    pred = pred.reindex(hourly.index.union(pred.index)).fillna(method='ffill')
    anomalies = detect_anomalies(hourly, pred, z_thresh=3, pct_thresh=0.3)
    anomalies[anomalies['is_anomaly']].to_csv(OUT_ANOM)
    print(f"Anomaly detection finished. {anomalies['is_anomaly'].sum()} anomalies found. Saved to {OUT_ANOM}")

if __name__ == "__main__":
    main()
