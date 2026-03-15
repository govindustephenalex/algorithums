from statsmodels.tsa.arima.model import ARIMA
import numpy as np

def train_arima_model(time_series, order=(1, 1, 1)):
    """
    ARIMA (AutoRegressive Integrated Moving Average) for forecasting demand.
    Captures temporal dependencies and trends in time-series data.
    """
    # Fit the ARIMA model
    try:
        model = ARIMA(time_series, order=order)
        model_fit = model.fit()
        return model_fit
    except Exception as e:
        print(f"Error fitting ARIMA: {e}")
        return None

if __name__ == "__main__":
    # Generate synthetic time-series data (e.g. daily rides)
    np.random.seed(0)
    time_points = 100
    noise = np.random.randn(time_points)
    trend = np.linspace(10, 50, time_points)
    data = trend + noise
    
    print("Fitting ARIMA on synthetic sequence...")
    # Using order (p=5, d=1, q=0)
    arima_fit = train_arima_model(data, order=(5, 1, 0))
    
    if arima_fit:
        print("ARIMA Model Summary:")
        # print(arima_fit.summary())
        
        # Forecasting next 5 steps
        forecast = arima_fit.forecast(steps=5)
        print("Predicted next 5 points:", forecast)
