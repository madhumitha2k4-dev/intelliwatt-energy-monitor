import os
import time
import csv
from pathlib import Path
from datetime import datetime

import pandas as pd
from twilio.rest import Client

# -----------------------
# File paths
# -----------------------
ANOM = Path("data/alerts/detected_anomalies.csv")
PREP = Path("data/processed/household_preprocessed.csv")
SENT_LOG = Path("data/alerts/sent_alerts_log.csv")

# -----------------------
# Twilio credentials
# -----------------------
TWILIO_SID =os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH =os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_FROM = "whatsapp:xxxxxxxx"
TO_WHATSAPP = "whatsapp:xxxxxxxxxx"

# -----------------------
# Anomaly detection params
# -----------------------
THRESHOLD_RATIO = 1.15   # 15% above predicted
ABS_THRESHOLD = 0.5      # fallback absolute threshold (kWh)
TWILIO_SAFE_LIMIT = 1500 # max char per message

# -----------------------
# Utilities
# -----------------------
def send_whatsapp_via_twilio(body: str, to_number: str):
    """Send a WhatsApp message through Twilio."""
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH)
        msg = client.messages.create(body=body, from_=TWILIO_WHATSAPP_FROM, to=to_number)
        print("✅ WhatsApp message sent:", msg.sid)
        return True
    except Exception as e:
        print("❌ WhatsApp sending error:", e)
        print("Message preview:", body[:400], "...")
        return False


def chunk_and_send_alerts(appliance_summary: dict, to_number: str):
    """Send long alerts in Twilio-safe message chunks."""
    items = sorted(
        appliance_summary.items(),
        key=lambda kv: (kv[1]["current"] - kv[1]["predicted"]),
        reverse=True
    )

    header = [
        "=== ALERT SUMMARY ===",
        "⚡ IntelliWatt Energy Alert",
        "",
        "Excessive power usage detected in the following:"
    ]

    lines = []
    for appliance, data in items:
        lines.append(
            f"{appliance} — peak {data['current']:.2f} kWh (normal {data['predicted']:.2f} kWh)"
        )

    if not lines:
        return 0

    cur = header.copy()
    msg_count = 0

    for line in lines:
        test = "\n".join(cur + ["", line, "", "Please check appliances."])
        if len(test) > TWILIO_SAFE_LIMIT:
            send_whatsapp_via_twilio("\n".join(cur + ["", "Please check appliances."]), to_number)
            msg_count += 1
            cur = header.copy()
            cur.append(line)
        else:
            cur.append(line)

    # send last chunk
    send_whatsapp_via_twilio("\n".join(cur + ["", "Please check appliances."]), to_number)
    msg_count += 1

    return msg_count


def log_sent_alerts(appliance_summary: dict, log_path: Path):
    """Log every alert event."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["timestamp_utc", "appliance", "current_kwh", "predicted_kwh", "delta"]

    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()

        ts = datetime.utcnow().isoformat()
        for appliance, data in appliance_summary.items():
            writer.writerow({
                "timestamp_utc": ts,
                "appliance": appliance,
                "current_kwh": data["current"],
                "predicted_kwh": data["predicted"],
                "delta": data["current"] - data["predicted"]
            })


# -----------------------
# Main loop
# -----------------------
def main():
    print("🚀 IntelliWatt alert system started. Checking every 1 minute.\n")

    while True:
        try:
            print("🔍 Checking for anomalies...\n")

            if not ANOM.exists() or not PREP.exists():
                print("⚠ Missing CSV files. Sleeping 10 seconds...")
                time.sleep(10)
                continue

            anomalies = pd.read_csv(ANOM, index_col=0, parse_dates=True)
            df = pd.read_csv(PREP, parse_dates=["datetime"], index_col="datetime")

            anomalies.index = pd.to_datetime(anomalies.index).tz_localize(None)
            df.index = pd.to_datetime(df.index).tz_localize(None)

            anomalies["is_anomaly"] = anomalies.get("is_anomaly", True).astype(bool)
            anomalies["predicted"] = pd.to_numeric(anomalies.get("predicted", 0), errors="coerce").fillna(0)

            flagged = anomalies[anomalies["is_anomaly"]]

            appliance_summary = {}

            for ts, row in flagged.iterrows():
                ts = pd.to_datetime(ts)

                mask = (df.index.hour == ts.hour) & (df.index.date == ts.date)
                hour_slice = df.loc[mask]

                if hour_slice.empty:
                    hour_slice = df.loc[ts - pd.Timedelta(hours=1) : ts + pd.Timedelta(hours=1)]

                if hour_slice.empty:
                    continue

                culprit = hour_slice.sort_values("Power_kWh", ascending=False).iloc[0]

                current = float(culprit["Power_kWh"])
                predicted = float(row["predicted"])

                predicted_f = max(predicted, 0.01)

                is_anom = False
                if predicted > 0:
                    is_anom = current > predicted_f * THRESHOLD_RATIO
                else:
                    is_anom = (current - predicted) > ABS_THRESHOLD or current > ABS_THRESHOLD

                if not is_anom:
                    continue

                key = f"{culprit['Room']} ({culprit['Equipment']})"
                if key not in appliance_summary or current > appliance_summary[key]["current"]:
                    appliance_summary[key] = {
                        "current": current,
                        "predicted": max(predicted, 0)
                    }

            if appliance_summary:
                log_sent_alerts(appliance_summary, SENT_LOG)
                msg_count = chunk_and_send_alerts(appliance_summary, TO_WHATSAPP)
                print(f"📤 Sent {msg_count} WhatsApp alert message(s).")

            else:
                print("✅ No anomalies detected.")

            print("\n⏳ Waiting 1 minute before next check...\n")
            time.sleep(60)      # <-- EXACT 1 minute WAIT

        except KeyboardInterrupt:
            print("\n🛑 Exiting system by user.")
            break
        except Exception as e:
            print("❌ Unexpected error:", e)
            print("Sleeping 15 seconds before retry...")
            time.sleep(15)


if __name__ == "__main__":
    main()