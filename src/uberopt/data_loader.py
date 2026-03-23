"""Data loading and cleaning utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import requests


NYC_LAT_RANGE = (40.5, 41.0)
NYC_LON_RANGE = (-74.3, -73.7)

HF_DATASET_REPO = "Pratik-kujur26/RideOptimization"


def load_data_from_huggingface(sample_size: Optional[int] = None) -> pd.DataFrame:
    """Load CSV data directly from Hugging Face dataset via URL."""
    
    file_names = [
        "uber-raw-data-apr14.csv",
        "uber-raw-data-may14.csv",
        "uber-raw-data-jun14.csv",
        "uber-raw-data-jul14.csv",
        "uber-raw-data-aug14.csv",
        "uber-raw-data-sep14.csv",
        "uber-raw-data-janjune-15.csv",
    ]
    
    dfs = []
    
    for file_name in file_names:
        print(f"Reading {file_name} from Hugging Face...")
        try:
            url = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main/{file_name}?download=true"
            df = pd.read_csv(url, low_memory=True)
            dfs.append(df)
            print(f"  Loaded {len(df)} rows")
            if sample_size and sum(len(d) for d in dfs) >= sample_size * 2:
                break
        except Exception as e:
            print(f"  Error reading {file_name}: {e}")
            continue
    
    if not dfs:
        raise FileNotFoundError("No data could be loaded from Hugging Face")
    
    df = pd.concat(dfs, ignore_index=True)
    
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
    
    return df


def load_uber_data(data_dir: Path | str, sample_size: Optional[int] = None) -> pd.DataFrame:
    """Load all Uber pickup data from CSV files."""
    data_dir = Path(data_dir)
    
    uber_files = list(data_dir.glob("uber-raw-data-*.csv"))
    other_files = list(data_dir.glob("other-*.csv"))
    
    all_files = uber_files + other_files
    
    if not all_files:
        raise FileNotFoundError(f"No Uber data files found in {data_dir}")
    
    dfs = []
    for f in sorted(all_files):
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
    
    df = df.loc[:, ~df.columns.duplicated()]
    
    date_time_cols = [c for c in df.columns if any(x in c for x in ["date", "time", "datetime"])]
    
    datetime_col = None
    for col in date_time_cols:
        if col != "datetime" or "datetime" not in df.columns:
            try:
                test = pd.to_datetime(df[col], errors="coerce")
                if test.notna().sum() > len(df) * 0.5:
                    datetime_col = col
                    break
            except:
                pass
    
    if datetime_col is None and "datetime" in df.columns:
        datetime_col = "datetime"
    
    if datetime_col:
        try:
            df["datetime"] = pd.to_datetime(df[datetime_col], errors="coerce")
        except:
            df["datetime"] = pd.to_datetime(df[datetime_col], infer_datetime_format=True, errors="coerce")
    else:
        df["datetime"] = pd.NaT
    
    valid_mask = ~df["datetime"].isna()
    if valid_mask.sum() == 0:
        raise ValueError(f"Cannot parse datetime. Available: {df.columns.tolist()}")
    
    other_cols = [c for c in df.columns if c not in ["datetime", "lat", "lon"] and any(x in c for x in ["date", "time"])]
    if other_cols:
        df = df.drop(columns=other_cols, errors="ignore")
    
    lat_col = next((c for c in df.columns if "lat" in c), None)
    lon_col = next((c for c in df.columns if "lon" in c), None)
    
    if not lat_col or not lon_col:
        raise ValueError(f"Cannot find lat/lon columns in: {df.columns.tolist()}")
    
    df = df.rename(columns={lat_col: "lat", lon_col: "lon"})
    
    df = df[valid_mask].copy()
    df = df.dropna(subset=["lat", "lon"])
    
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    
    df = df[(df["lat"] >= NYC_LAT_RANGE[0]) & (df["lat"] <= NYC_LAT_RANGE[1])]
    df = df[(df["lon"] >= NYC_LON_RANGE[0]) & (df["lon"] <= NYC_LON_RANGE[1])]
    df = df[(df["lat"] != 0) | (df["lon"] != 0)]
    
    df.reset_index(drop=True, inplace=True)
    
    return df


def load_and_clean(data_dir: Path | str, sample_size: Optional[int] = None) -> pd.DataFrame:
    """Convenience function to load and clean data in one step."""
    df = load_uber_data(data_dir, sample_size)
    return clean_data(df)
