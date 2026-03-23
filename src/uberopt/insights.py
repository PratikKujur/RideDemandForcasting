"""Business insights generation from ride demand data."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any


def get_peak_hours(df: pd.DataFrame) -> Dict[str, Any]:
    """Identify peak demand hours."""
    hourly = df.groupby("hour").size()
    hourly_avg = hourly / df["date"].nunique()
    
    peak_threshold = hourly_avg.quantile(0.75)
    peak_hours = hourly_avg[hourly_avg >= peak_threshold].index.tolist()
    
    morning_peak = [h for h in peak_hours if 5 <= h < 12]
    evening_peak = [h for h in peak_hours if 12 <= h < 24]
    
    return {
        "all_peak_hours": sorted(peak_hours),
        "morning_peak": sorted(morning_peak) if morning_peak else [],
        "evening_peak": sorted(evening_peak) if evening_peak else [],
        "peak_threshold": peak_threshold,
        "max_hour": hourly_avg.idxmax(),
        "max_demand": hourly_avg.max()
    }


def get_weekend_vs_weekday_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compare weekend and weekday demand patterns."""
    weekday_df = df[df["is_weekend"] == 0]
    weekend_df = df[df["is_weekend"] == 1]
    
    weekday_avg = len(weekday_df) / weekday_df["date"].nunique()
    weekend_avg = len(weekend_df) / weekend_df["date"].nunique()
    
    change_pct = ((weekend_avg - weekday_avg) / weekday_avg) * 100 if weekday_avg > 0 else 0
    
    weekday_hourly = weekday_df.groupby("hour").size() / weekday_df["date"].nunique()
    weekend_hourly = weekend_df.groupby("hour").size() / weekend_df["date"].nunique()
    
    late_night_weekday = weekday_df[weekday_df["hour"] >= 21].shape[0]
    late_night_weekend = weekend_df[weekend_df["hour"] >= 21].shape[0]
    
    return {
        "weekday_daily_avg": round(weekday_avg, 2),
        "weekend_daily_avg": round(weekend_avg, 2),
        "weekend_change_pct": round(change_pct, 2),
        "weekday_late_night_rides": late_night_weekday,
        "weekend_late_night_rides": late_night_weekend,
        "weekend_late_night_increase": round(
            ((late_night_weekend / (weekend_df["date"].nunique()) if weekend_df["date"].nunique() > 0 else 0) /
             (late_night_weekday / (weekday_df["date"].nunique()) if weekday_df["date"].nunique() > 0 else 1) - 1) * 100, 2
        ) if late_night_weekday > 0 else 0
    }


def get_location_insights(df: pd.DataFrame, top_n: int = 20) -> Dict[str, Any]:
    """Analyze high-demand locations."""
    zone_counts = df.groupby(["lat", "lon"]).size().reset_index(name="pickup_count")
    zone_counts = zone_counts.sort_values("pickup_count", ascending=False)
    
    total_rides = zone_counts["pickup_count"].sum()
    zone_counts["pct_of_total"] = (zone_counts["pickup_count"] / total_rides) * 100
    zone_counts["cumulative_pct"] = zone_counts["pct_of_total"].cumsum()
    
    top_zones = zone_counts.head(top_n)
    top_20_pct = top_zones["cumulative_pct"].iloc[-1]
    
    return {
        "top_locations": zone_counts.head(top_n).to_dict("records"),
        "top_20_locations_pct": round(top_20_pct, 2),
        "total_zones": len(zone_counts),
        "top_location": {
            "lat": zone_counts.iloc[0]["lat"],
            "lon": zone_counts.iloc[0]["lon"],
            "count": int(zone_counts.iloc[0]["pickup_count"])
        }
    }


def get_temporal_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze temporal demand patterns."""
    bucket_demand = df.groupby("hour_bucket").size()
    total = bucket_demand.sum()
    
    bucket_pct = (bucket_demand / total * 100).to_dict()
    
    peak_periods = df[df["is_peak_period"] == 1]
    non_peak = df[df["is_peak_period"] == 0]
    
    peak_avg = len(peak_periods) / peak_periods["date"].nunique() if peak_periods["date"].nunique() > 0 else 0
    non_peak_avg = len(non_peak) / non_peak["date"].nunique() if non_peak["date"].nunique() > 0 else 0
    
    return {
        "bucket_distribution_pct": {k: round(v, 2) for k, v in bucket_pct.items()},
        "peak_period_daily_avg": round(peak_avg, 2),
        "non_peak_daily_avg": round(non_peak_avg, 2),
        "peak_vs_nonpeak_ratio": round(peak_avg / non_peak_avg, 2) if non_peak_avg > 0 else 0
    }


def get_monthly_trends(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze monthly demand trends."""
    monthly = df.groupby(["year", "month"]).size().reset_index(name="demand_count")
    
    if len(monthly) > 1:
        first_month = monthly.iloc[0]["demand_count"]
        last_month = monthly.iloc[-1]["demand_count"]
        growth = ((last_month - first_month) / first_month) * 100 if first_month > 0 else 0
    else:
        growth = 0
    
    return {
        "monthly_counts": monthly.to_dict("records"),
        "growth_pct": round(growth, 2),
        "max_month": int(monthly.loc[monthly["demand_count"].idxmax(), "month"]),
        "min_month": int(monthly.loc[monthly["demand_count"].idxmin(), "month"])
    }


def generate_business_insights(df: pd.DataFrame) -> List[str]:
    """Generate actionable business insights from the data."""
    insights = []
    
    peak_info = get_peak_hours(df)
    if peak_info["all_peak_hours"]:
        hours_str = ", ".join([f"{h}:00" for h in peak_info["all_peak_hours"]])
        insights.append(f"Peak demand occurs during hours: {hours_str}")
    
    if peak_info["morning_peak"]:
        morning_str = ", ".join([f"{h}:00" for h in peak_info["morning_peak"]])
        insights.append(f"Morning rush: High demand between {morning_str}")
    
    if peak_info["evening_peak"]:
        evening_str = ", ".join([f"{h}:00" for h in peak_info["evening_peak"]])
        insights.append(f"Evening rush: High demand between {evening_str}")
    
    weekend_info = get_weekend_vs_weekday_stats(df)
    if weekend_info["weekend_change_pct"] > 0:
        insights.append(
            f"Weekend demand is {abs(weekend_info['weekend_change_pct'])}% "
            f"{'higher' if weekend_info['weekend_change_pct'] > 0 else 'lower'} than weekdays"
        )
    
    if weekend_info.get("weekend_late_night_increase", 0) > 0:
        insights.append(
            f"Weekend late-night (after 9 PM) demand increases by "
            f"{weekend_info['weekend_late_night_increase']}%"
        )
    
    location_info = get_location_insights(df)
    if location_info["top_20_locations_pct"]:
        insights.append(
            f"Top 20 demand locations generate {location_info['top_20_locations_pct']}% "
            f"of total rides"
        )
    
    temporal_info = get_temporal_patterns(df)
    if temporal_info.get("peak_vs_nonpeak_ratio", 0) > 1:
        insights.append(
            f"Peak period demand is {temporal_info['peak_vs_nonpeak_ratio']}x "
            f"higher than non-peak periods"
        )
    
    return insights


def get_all_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Get comprehensive insights dictionary."""
    return {
        "peak_hours": get_peak_hours(df),
        "weekend_vs_weekday": get_weekend_vs_weekday_stats(df),
        "location_insights": get_location_insights(df),
        "temporal_patterns": get_temporal_patterns(df),
        "monthly_trends": get_monthly_trends(df),
        "business_insights": generate_business_insights(df)
    }
