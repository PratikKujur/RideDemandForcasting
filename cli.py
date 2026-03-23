#!/usr/bin/env python3
"""CLI for Ride Demand Analysis."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from uberopt.data_loader import load_and_clean
from uberopt.features import engineer_features, create_hourly_demand
from uberopt.forecast import get_forecast
from uberopt.insights import get_all_insights
from uberopt.eda import create_all_eda_plots


def main():
    parser = argparse.ArgumentParser(description="Ride Demand Analytics CLI")
    parser.add_argument("data_dir", help="Path to data directory")
    parser.add_argument("--sample", type=int, default=None, help="Sample size")
    parser.add_argument("--output", "-o", default="output", help="Output directory")
    parser.add_argument("--forecast", action="store_true", help="Run forecasting")
    parser.add_argument("--hours", type=int, default=48, help="Forecast horizon")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    print(f"Loading data from {args.data_dir}...")
    df = load_and_clean(args.data_dir, args.sample)
    df = engineer_features(df)
    print(f"Loaded {len(df):,} rides from {df['date'].nunique()} days")
    
    print("\nGenerating EDA plots...")
    create_all_eda_plots(df, save_dir=str(output_dir))
    print(f"Plots saved to {output_dir}")
    
    if args.forecast:
        print(f"\nGenerating {args.hours}-hour forecast...")
        forecast_df = get_forecast(df, model_type="prophet", periods=args.hours)
        forecast_df.to_csv(output_dir / "forecast.csv", index=False)
        print(f"Forecast saved to {output_dir / 'forecast.csv'}")
    
    print("\n" + "=" * 50)
    print("BUSINESS INSIGHTS")
    print("=" * 50)
    
    insights = get_all_insights(df)
    for insight in insights["business_insights"]:
        print(f"• {insight}")
    
    print("\nKey Metrics:")
    peak = insights["peak_hours"]
    print(f"  Peak Hours: {', '.join([f'{h}:00' for h in peak['all_peak_hours']])}")
    
    ww = insights["weekend_vs_weekday"]
    print(f"  Weekday Avg: {ww['weekday_daily_avg']:,.0f} rides/day")
    print(f"  Weekend Avg: {ww['weekend_daily_avg']:,.0f} rides/day")
    
    loc = insights["location_insights"]
    print(f"  Top 20% locations: {loc['top_20_locations_pct']}% of rides")


if __name__ == "__main__":
    main()
