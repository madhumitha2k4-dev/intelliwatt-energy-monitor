import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

# Load the preprocessed data
try:
    # Try to load the preprocessed data
    df = pd.read_csv(DATA_DIR / "household_preprocessed.csv", parse_dates=['datetime'], index_col='datetime')
    
    # Resample to hourly if needed
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    # Filter for Living Room if needed
    if 'Room' in df.columns:
        living_room_data = df[df['Room'] == 'Living Room']
        hourly_data = living_room_data['Power_kWh'].resample('H').mean()
    else:
        hourly_data = df['Power_kWh'].resample('H').mean()
    
    # Load ARIMA predictions
    arima_pred = pd.read_csv(MODEL_DIR / "arima_pred_Living_Room.csv", index_col=0, parse_dates=True)
    
    # Create the plot
    plt.figure(figsize=(14, 7))
    
    # Plot actual data (last 7 days for clarity)
    plot_data = hourly_data.last('7D')
    plt.plot(plot_data.index, plot_data, label='Actual Power (kWh)', color='blue', alpha=0.7)
    
    # Plot predictions
    plt.plot(arima_pred.index, arima_pred['predicted_mean'], 
             label='ARIMA Forecast', color='red', linestyle='--')
    
    # Add vertical line to separate history and forecast
    if len(plot_data) > 0:
        last_actual = plot_data.index[-1]
        plt.axvline(x=last_actual, color='green', linestyle='--', alpha=0.7)
        plt.text(last_actual, plt.ylim()[1]*0.9, ' Forecast', color='green')
    
    # Customize the plot
    plt.title('Living Room Power Consumption: Actual vs ARIMA Forecast')
    plt.xlabel('Date')
    plt.ylabel('Power (kWh)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    output_path = MODEL_DIR / 'arima_forecast_plot.png'
    plt.savefig(output_path)
    print(f"Plot saved to: {output_path}")
    
    # Show the plot
    plt.show()
    
except Exception as e:
    print(f"Error: {e}")
    print("\nTroubleshooting tips:")
    print("1. Make sure the data files exist in the expected locations:")
    print(f"   - {DATA_DIR}/household_preprocessed.csv")
    print(f"   - {MODEL_DIR}/arima_pred_Living_Room.csv")
    print("2. Check if the CSV files contain the expected columns")
    print("3. Verify the datetime format in your CSV files")
