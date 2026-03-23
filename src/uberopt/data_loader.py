"""Data loading and cleaning utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


NYC_LAT_RANGE = (40.5, 41.0)
NYC_LON_RANGE = (-74.3, -73.7)


def load_uber_data(data_dir: Path | str, sample_size: Optional[int] = None) -> pd.DataFrame:
    """Load all Uber pickup data from CSV files."""
    data_dir = Path(data_dir)
    
    uber_files = list(data_dir.glob("uber-raw-data-*.csv"))
    if not uber_files:
        raise FileNotFoundError(f"No Uber data files found in {data_dir}")
    
    dfs = []
    for f in sorted(uber_files):
        df = pd.read_csv(f)
        dfs.append(df)
    
    df = pd.concat(dfs, ignore_index=True)
    
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
    
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data by handling missing values and outliers."""
    df = df.copy()
    
    df.columns = df.columns.str.lower().str.replace("/", "_").str.replace(" ", "_")
    
    if "date_time" in df.columns:
        df["datetime"] = pd.to_datetime(df["date_time"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    elif "_datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        raise ValueError(f"Cannot find datetime column in {df.columns.tolist()}")
    
    required_cols = ["datetime", "lat", "lon"]
    df = df.dropna(subset=required_cols)
    
    df = df[(df["lat"] >= NYC_LAT_RANGE[0]) & (df["lat"] <= NYC_LAT_RANGE[1])]
    df = df[(df["lon"] >= NYC_LON_RANGE[0]) & (df["lon"] <= NYC_LON_RANGE[1])]
    
    df = df[df["lat"] != 0]
    df = df[df["lon"] != 0]
    
    df.reset_index(drop=True, inplace=True)
    
    return df


def load_and_clean(data_dir: Path | str, sample_size: Optional[int] = None) -> pd.DataFrame:
    """Convenience function to load and clean data in one step."""
    df = load_uber_data(data_dir, sample_size)
    return clean_data(df)
