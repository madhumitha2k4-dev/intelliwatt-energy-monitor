# dashboard_app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

PREP = Path("data/processed/household_preprocessed.csv")
ANOM = Path("data/alerts/detected_anomalies.csv")
ALERT_SOUND = "alert_sample.mp3"  # place a short mp3 in project root or use a URL

st.set_page_config(page_title="IntelliWatt Dashboard", layout="wide")

st.title("IntelliWatt — Household Energy Dashboard")

# Load data
df = pd.read_csv(PREP, parse_dates=['datetime'], index_col='datetime')
hourly = df['Power_kWh'].resample('H').sum().reset_index()
hourly = hourly.rename(columns={'datetime':'ds', 'Power_kWh':'actual'})

# Load Prophet forecast if present
prophet_file = Path("models/prophet_forecast.csv")
if prophet_file.exists():
    forecast = pd.read_csv(prophet_file, parse_dates=['ds'])
    merged = hourly.merge(forecast[['ds','yhat']], on='ds', how='left')
    fig = px.line(merged, x='ds', y=['actual','yhat'], labels={'value':'kWh','ds':'Datetime'}, title="Actual vs Forecast")
else:
    fig = px.line(hourly, x='ds', y='actual', title="Actual Power (Hourly)")

st.plotly_chart(fig, use_container_width=True)

# Show anomalies
if ANOM.exists():
    anomalies = pd.read_csv(ANOM, index_col=0, parse_dates=True)
    st.subheader("Detected Anomalies")
    st.dataframe(anomalies[anomalies['is_anomaly']])
    # allow playing alert sound for selected anomaly
    if st.button("Play Alert Sound"):
        # If you have an mp3, Streamlit will play; else show message
        if Path(ALERT_SOUND).exists():
            st.audio(ALERT_SOUND)
        else:
            st.info("Place alert_sample.mp3 in project root to play sound in the dashboard.")
else:
    st.info("No anomaly file found yet. Run anomaly_detect.py first.")

# Recent usage by room/equipment table
st.subheader("Recent high consumers (top 10 rows)")
recent = df.sort_values('Power_kWh', ascending=False).head(10)
st.table(recent[['Room','Equipment','Power_kWh','Status']])
