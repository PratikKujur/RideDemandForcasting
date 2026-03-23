"""Exploratory Data Analysis visualizations."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from typing import Optional


sns.set_style("whitegrid")
PALETTE = "viridis"


def plot_hourly_demand(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Plot average demand by hour of day."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    else:
        fig = ax.figure
    
    hourly_avg = df.groupby("hour").size() / df["date"].nunique()
    
    colors = ["#e74c3c" if h in [8, 9, 17, 18, 19, 20] else "#3498db" 
              for h in hourly_avg.index]
    
    bars = ax.bar(hourly_avg.index, hourly_avg.values, color=colors, edgecolor="white")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Average Rides per Hour", fontsize=12)
    ax.set_title("Hourly Ride Demand Pattern", fontsize=14, fontweight="bold")
    ax.set_xticks(range(24))
    
    return fig


def plot_weekday_comparison(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Compare weekday vs weekend demand by hour."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    else:
        fig = ax.figure
    
    weekday_mask = df["is_weekend"] == 0
    weekend_mask = df["is_weekend"] == 1
    
    weekday_hourly = df[weekday_mask].groupby("hour").size() / df[weekday_mask]["date"].nunique()
    weekend_hourly = df[weekend_mask].groupby("hour").size() / df[weekend_mask]["date"].nunique()
    
    width = 0.35
    x = np.arange(24)
    
    ax.bar(x - width/2, weekday_hourly.values, width, label="Weekday", color="#3498db")
    ax.bar(x + width/2, weekend_hourly.values, width, label="Weekend", color="#e74c3c")
    
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Average Rides per Hour", fontsize=12)
    ax.set_title("Weekday vs Weekend Demand Pattern", fontsize=14, fontweight="bold")
    ax.set_xticks(range(24))
    ax.legend()
    
    return fig


def plot_daily_trend(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Plot daily demand over time."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 6))
    else:
        fig = ax.figure
    
    daily = df.groupby("date").size().reset_index(name="demand_count")
    daily["date"] = pd.to_datetime(daily["date"])
    
    ax.plot(daily["date"], daily["demand_count"], color="#3498db", linewidth=1.5)
    ax.fill_between(daily["date"], daily["demand_count"], alpha=0.3, color="#3498db")
    
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Daily Rides", fontsize=12)
    ax.set_title("Daily Ride Demand Trend", fontsize=14, fontweight="bold")
    
    return fig


def plot_heatmap(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Create hour vs weekday heatmap."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 6))
    else:
        fig = ax.figure
    
    pivot = df.pivot_table(
        index="weekday", 
        columns="hour", 
        values="datetime",
        aggfunc="count",
        fill_value=0
    )
    
    pivot = pivot / df["date"].nunique()
    
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    
    sns.heatmap(
        pivot, 
        cmap=PALETTE, 
        ax=ax,
        xticklabels=range(24),
        yticklabels=weekday_names,
        cbar_kws={"label": "Avg Rides per Hour"}
    )
    
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Day of Week", fontsize=12)
    ax.set_title("Demand Heatmap: Hour vs Weekday", fontsize=14, fontweight="bold")
    
    return fig


def plot_monthly_trend(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Plot monthly demand trends."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    else:
        fig = ax.figure
    
    monthly = df.groupby(["year", "month"]).size().reset_index(name="demand_count")
    monthly["period"] = monthly["year"].astype(str) + "-" + monthly["month"].astype(str).str.zfill(2)
    
    ax.bar(range(len(monthly)), monthly["demand_count"], color="#9b59b6", edgecolor="white")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["period"], rotation=45, ha="right")
    
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Total Rides", fontsize=12)
    ax.set_title("Monthly Ride Demand", fontsize=14, fontweight="bold")
    
    return fig


def plot_hour_bucket_demand(df: pd.DataFrame, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Plot demand by time bucket."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure
    
    bucket_order = ["morning", "midday", "evening", "night"]
    
    bucket_demand = (
        df.groupby("hour_bucket")
        .size()
        .reindex(bucket_order)
    )
    
    colors = ["#f39c12", "#27ae60", "#e74c3c", "#3498db"]
    
    ax.bar(bucket_demand.index, bucket_demand.values, color=colors, edgecolor="white")
    ax.set_xlabel("Time of Day", fontsize=12)
    ax.set_ylabel("Total Rides", fontsize=12)
    ax.set_title("Demand by Time Bucket", fontsize=14, fontweight="bold")
    
    return fig


def create_all_eda_plots(df: pd.DataFrame, save_dir: Optional[str] = None):
    """Generate all EDA plots and optionally save them."""
    plots = [
        ("hourly_demand.png", plot_hourly_demand),
        ("weekday_comparison.png", plot_weekday_comparison),
        ("daily_trend.png", plot_daily_trend),
        ("heatmap.png", plot_heatmap),
        ("monthly_trend.png", plot_monthly_trend),
        ("hour_bucket.png", plot_hour_bucket_demand),
    ]
    
    figures = {}
    for filename, plot_func in plots:
        fig = plot_func(df)
        figures[filename] = fig
        if save_dir:
            fig.savefig(f"{save_dir}/{filename}", dpi=150, bbox_inches="tight")
    
    return figures
