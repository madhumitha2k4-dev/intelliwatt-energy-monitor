# This is a temporary script to run the alerts system without emojis
import sys
import os

# Redirect stdout to handle encoding
sys.stdout.reconfigure(encoding='utf-8')

# Import the alerts module
from data.alerts.alerts import main as run_alerts

if __name__ == "__main__":
    print("Starting IntelliWatt alert system...")
    try:
        run_alerts()
    except KeyboardInterrupt:
        print("\nAlert system stopped by user.")
    except Exception as e:
        print(f"Error running alerts: {e}")
