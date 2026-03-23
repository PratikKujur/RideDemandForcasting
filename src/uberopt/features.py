"""Feature engineering for ride demand analysis."""

import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract time-based features from datetime."""
    df = df.copy()
    
    df["hour"] = df["datetime"].dt.hour
    df["day"] = df["datetime"].dt.day
    df["weekday"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year
    df["date"] = df["datetime"].dt.date
    
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
    
    return df


def add_hour_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Create hour buckets for demand analysis."""
    df = df.copy()
    
    def get_bucket(hour: int) -> str:
        if 5 <= hour < 10:
            return "morning"
        elif 10 <= hour < 16:
            return "midday"
        elif 16 <= hour < 20:
            return "evening"
        else:
            return "night"
    
    df["hour_bucket"] = df["hour"].apply(get_bucket)
    
    return df


def add_peak_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Mark peak hours and peak days."""
    df = df.copy()
    
    df["is_peak_hour"] = df["hour"].isin([8, 9, 17, 18, 19, 20]).astype(int)
    
    weekday = df["weekday"] < 5
    peak_hour = df["hour"].isin([8, 9, 17, 18, 19, 20])
    df["is_peak_period"] = (weekday & peak_hour).astype(int)
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps."""
    df = add_time_features(df)
    df = add_hour_bucket(df)
    df = add_peak_flags(df)
    return df


def create_hourly_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rides by hour for time series analysis."""
    hourly = (
        df.groupby(df["datetime"].dt.floor("h"))
        .size()
        .reset_index(name="demand_count")
    )
    hourly.columns = ["datetime", "demand_count"]
    return hourly


def create_daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rides by day."""
    daily = (
        df.groupby("date")
        .size()
        .reset_index(name="demand_count")
    )
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def create_location_clusters(
    df: pd.DataFrame, 
    n_clusters: int = 10
) -> pd.DataFrame:
    """Simple location clustering using grid-based approach."""
    df = df.copy()
    
    lat_bins = 20
    lon_bins = 20
    
    df["lat_bin"] = pd.cut(df["lat"], bins=lat_bins, labels=range(lat_bins))
    df["lon_bin"] = pd.cut(df["lon"], bins=lon_bins, labels=range(lon_bins))
    
    df["zone"] = (
        df["lat_bin"].astype(str) + "_" + df["lon_bin"].astype(str)
    )
    
    return df


def get_zone_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Get demand counts by zone."""
    if "zone" not in df.columns:
        df = create_location_clusters(df)
    
    zone_demand = (
        df.groupby(["lat", "lon"])
        .size()
        .reset_index(name="pickup_count")
    )
    
    return zone_demand.sort_values("pickup_count", ascending=False)
