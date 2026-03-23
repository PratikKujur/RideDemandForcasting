"""Time series forecasting for ride demand."""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
import warnings


try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


class DemandForecast:
    """Base class for demand forecasting."""
    
    def __init__(self):
        self.model = None
        self.forecast_df = None
    
    def fit(self, df: pd.DataFrame) -> "DemandForecast":
        raise NotImplementedError
    
    def predict(self, periods: int) -> pd.DataFrame:
        raise NotImplementedError
    
    def get_forecast(self, periods: int) -> pd.DataFrame:
        self.fit(self.training_data)
        return self.predict(periods)


class ProphetForecast(DemandForecast):
    """Facebook Prophet-based forecasting."""
    
    def __init__(self, **kwargs):
        super().__init__()
        self.config = {
            "daily_seasonality": True,
            "weekly_seasonality": True,
            "yearly_seasonality": False,
            "changepoint_prior_scale": 0.05,
            **kwargs
        }
    
    def fit(self, df: pd.DataFrame) -> "ProphetForecast":
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not installed. Run: pip install prophet")
        
        prophet_df = df.copy()
        prophet_df.columns = ["ds", "y"]
        
        self.model = Prophet(**self.config)
        self.model.fit(prophet_df)
        self.training_data = df
        
        return self
    
    def predict(self, periods: int) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        future = self.model.make_future_dataframe(periods=periods, freq="h")
        forecast = self.model.predict(future)
        
        self.forecast_df = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        self.forecast_df.columns = ["datetime", "predicted_demand", "lower_bound", "upper_bound"]
        
        self.forecast_df["predicted_demand"] = self.forecast_df["predicted_demand"].clip(lower=0)
        
        return self.forecast_df


class MovingAverageForecast(DemandForecast):
    """Simple moving average forecast."""
    
    def __init__(self, window: int = 24):
        super().__init__()
        self.window = window
    
    def fit(self, df: pd.DataFrame) -> "MovingAverageForecast":
        self.training_data = df
        self.model = df.set_index("datetime")["demand_count"].rolling(
            window=self.window, min_periods=1
        ).mean().iloc[-1]
        return self
    
    def predict(self, periods: int) -> pd.DataFrame:
        last_datetime = self.training_data["datetime"].max()
        
        future_dates = pd.date_range(
            start=last_datetime + pd.Timedelta(hours=1),
            periods=periods,
            freq="H"
        )
        
        predictions = pd.DataFrame({
            "datetime": future_dates,
            "predicted_demand": self.model,
            "lower_bound": self.model * 0.8,
            "upper_bound": self.model * 1.2
        })
        
        self.forecast_df = predictions
        return predictions


class ARIMAForecast(DemandForecast):
    """ARIMA-based forecasting."""
    
    def __init__(self, order: tuple = (5, 1, 0)):
        super().__init__()
        self.order = order
    
    def fit(self, df: pd.DataFrame) -> "ARIMAForecast":
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels is not installed.")
        
        self.training_data = df
        ts = df.set_index("datetime")["demand_count"]
        
        self.model = ARIMA(ts, order=self.order)
        self.fitted_model = self.model.fit()
        
        return self
    
    def predict(self, periods: int) -> pd.DataFrame:
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        forecast = self.fitted_model.forecast(steps=periods)
        last_datetime = self.training_data["datetime"].max()
        
        future_dates = pd.date_range(
            start=last_datetime + pd.Timedelta(hours=1),
            periods=periods,
            freq="H"
        )
        
        predictions = pd.DataFrame({
            "datetime": future_dates,
            "predicted_demand": forecast.values,
            "lower_bound": forecast.values * 0.85,
            "upper_bound": forecast.values * 1.15
        })
        
        predictions["predicted_demand"] = predictions["predicted_demand"].clip(lower=0)
        predictions["lower_bound"] = predictions["lower_bound"].clip(lower=0)
        
        self.forecast_df = predictions
        return predictions


def prepare_forecast_data(df: pd.DataFrame, freq: str = "H") -> pd.DataFrame:
    """Prepare data for forecasting."""
    if freq == "H":
        ts_df = df.groupby(df["datetime"].dt.floor("h")).size().reset_index(name="demand_count")
    else:
        ts_df = df.groupby(df["datetime"].dt.floor("D")).size().reset_index(name="demand_count")
    
    return ts_df


def get_forecast(
    df: pd.DataFrame,
    model_type: str = "prophet",
    periods: int = 24,
    freq: str = "H",
    **kwargs
) -> pd.DataFrame:
    """Convenience function to get forecast."""
    ts_df = prepare_forecast_data(df, freq)
    
    models = {
        "prophet": ProphetForecast,
        "ma": MovingAverageForecast,
        "arima": ARIMAForecast
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")
    
    model = models[model_type](**kwargs)
    model.fit(ts_df)
    
    return model.predict(periods)


def get_model_performance(df: pd.DataFrame, model_type: str = "prophet", test_size: int = 48) -> Dict[str, float]:
    """Calculate forecast model performance metrics."""
    ts_df = prepare_forecast_data(df)
    
    train = ts_df.iloc[:-test_size]
    test = ts_df.iloc[-test_size:]
    
    models = {
        "prophet": ProphetForecast,
        "ma": MovingAverageForecast,
        "arima": ARIMAForecast
    }
    
    model = models[model_type]()
    model.fit(train)
    predictions = model.predict(test_size)
    
    y_true = test["demand_count"].values
    y_pred = predictions["predicted_demand"].values[:len(y_true)]
    
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    return {"MAE": mae, "MAPE": mape, "RMSE": rmse}
