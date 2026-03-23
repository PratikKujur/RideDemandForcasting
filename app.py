"""Streamlit Dashboard for Ride Demand Forecasting & Analytics."""
import os
import sys
from pathlib import Path

if hasattr(sys, '_MEIPASS'):
    base_path = Path(sys._MEIPASS)
else:
    base_path = Path(__file__).parent

sys.path.insert(0, str(base_path / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from uberopt.data_loader import load_and_clean, load_data_from_huggingface, clean_data
from uberopt.features import engineer_features, create_hourly_demand, get_zone_demand
from uberopt.forecast import get_forecast, prepare_forecast_data
from uberopt.insights import get_all_insights

st.set_page_config(
    page_title="Ride Demand Analytics",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .insight-box {
        background-color: #f0f4f8;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1E88E5;
        margin: 0.5rem 0;
        color: #1a1a1a;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def load_data(data_path: str, sample_size: int = None):
    """Load and process data with caching."""
    df = load_and_clean(data_path, sample_size)
    df = engineer_features(df)
    return df


def create_hourly_chart(df: pd.DataFrame):
    """Create hourly demand bar chart."""
    hourly_avg = df.groupby("hour").size() / df["date"].nunique()
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hourly_avg.index,
        y=hourly_avg.values,
        marker_color=["#e74c3c" if h in [8, 9, 17, 18, 19, 20] else "#3498db" for h in hourly_avg.index],
        text=[f"{v:.0f}" for v in hourly_avg.values],
        textposition="outside"
    ))
    
    fig.update_layout(
        title="Average Hourly Ride Demand",
        xaxis_title="Hour of Day",
        yaxis_title="Average Rides per Hour",
        template="plotly_white",
        height=400
    )
    
    return fig


def create_weekday_comparison(df: pd.DataFrame):
    """Create weekday vs weekend comparison."""
    weekday_mask = df["is_weekend"] == 0
    weekend_mask = df["is_weekend"] == 1
    
    weekday_hourly = df[weekday_mask].groupby("hour").size() / df[weekday_mask]["date"].nunique()
    weekend_hourly = df[weekend_mask].groupby("hour").size() / df[weekend_mask]["date"].nunique()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(24)), y=weekday_hourly.values,
        mode="lines+markers", name="Weekday", line=dict(color="#3498db", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=list(range(24)), y=weekend_hourly.values,
        mode="lines+markers", name="Weekend", line=dict(color="#e74c3c", width=2)
    ))
    
    fig.update_layout(
        title="Weekday vs Weekend Demand Pattern",
        xaxis_title="Hour of Day",
        yaxis_title="Average Rides per Hour",
        template="plotly_white",
        height=400
    )
    
    return fig


def create_daily_trend(df: pd.DataFrame):
    """Create daily demand trend."""
    daily = df.groupby("date").size().reset_index(name="demand_count")
    daily["date"] = pd.to_datetime(daily["date"])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["demand_count"],
        mode="lines", fill="tozeroy", line=dict(color="#3498db")
    ))
    
    fig.update_layout(
        title="Daily Ride Demand Trend",
        xaxis_title="Date",
        yaxis_title="Total Rides",
        template="plotly_white",
        height=400
    )
    
    return fig


def create_heatmap(df: pd.DataFrame):
    """Create hour vs weekday heatmap."""
    pivot = df.pivot_table(
        index="weekday", 
        columns="hour", 
        values="datetime",
        aggfunc="count",
        fill_value=0
    )
    pivot = pivot / df["date"].nunique()
    
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    
    fig = px.imshow(
        pivot.values,
        x=list(range(24)),
        y=weekday_names,
        color_continuous_scale="Viridis",
        labels=dict(x="Hour", y="Day", color="Avg Rides")
    )
    
    fig.update_layout(
        title="Demand Heatmap: Hour vs Weekday",
        template="plotly_white",
        height=400
    )
    
    return fig


def create_map(df: pd.DataFrame, sample_size: int = 10000):
    """Create pickup density map."""
    map_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    
    fig = px.density_mapbox(
        map_df,
        lat="lat",
        lon="lon",
        radius=5,
        center=dict(lat=40.758, lon=-73.985),
        zoom=11,
        mapbox_style="carto-positron",
        title="Pickup Location Density"
    )
    
    fig.update_layout(height=500)
    
    return fig


def create_forecast_chart(history_df: pd.DataFrame, forecast_df: pd.DataFrame):
    """Create forecast visualization."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=history_df["datetime"],
        y=history_df["demand_count"],
        mode="lines",
        name="Historical",
        line=dict(color="#3498db")
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df["datetime"],
        y=forecast_df["predicted_demand"],
        mode="lines",
        name="Forecast",
        line=dict(color="#e74c3c")
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df["datetime"].tolist() + forecast_df["datetime"].tolist()[::-1],
        y=forecast_df["upper_bound"].tolist() + forecast_df["lower_bound"].tolist()[::-1],
        fill="toself",
        fillcolor="rgba(231,76,60,0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Interval"
    ))
    
    fig.update_layout(
        title="Demand Forecast (Next 48 Hours)",
        xaxis_title="Date/Time",
        yaxis_title="Predicted Rides",
        template="plotly_white",
        height=400
    )
    
    return fig


def main():
    st.markdown('<h1 class="main-header">🚗 Ride Demand Forecasting & Analytics</h1>', unsafe_allow_html=True)
    
    st.sidebar.header("⚙️ Configuration")
    
    data_source = st.sidebar.radio(
        "Data Source",
        ["Local Folder", "Hugging Face Dataset"],
        index=1,
        help="Choose where to load data from"
    )
    
    if data_source == "Local Folder":
        data_path = st.sidebar.text_input(
            "Data Directory",
            value="data/archive",
            help="Path to the folder containing Uber data CSV files"
        )
    else:
        data_path = "data/archive"
        st.sidebar.info("Loading data from Hugging Face: Pratik-kujur26/RideOptimization")
    
    sample_size = st.sidebar.slider(
        "Sample Size",
        min_value=10000,
        max_value=500000,
        value=100000,
        step=10000,
        help="Number of records to load (for performance)"
    )
    
    forecast_hours = st.sidebar.slider(
        "Forecast Horizon",
        min_value=12,
        max_value=72,
        value=24,
        step=12,
        help="Hours to forecast ahead"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This dashboard analyzes Uber ride demand data from NYC, "
        "provides demand forecasting, and generates actionable business insights."
    )
    
    try:
        with st.spinner("Loading and processing data..."):
            if data_source == "Hugging Face Dataset":
                df_raw = load_data_from_huggingface(sample_size)
                df = clean_data(df_raw)
                df = engineer_features(df)
            else:
                df = load_data(data_path, sample_size)
        
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Overview",
            "📈 Demand Analysis",
            "🔮 Forecast",
            "💡 Insights"
        ])
        
        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_rides = len(df)
                st.metric("Total Rides", f"{total_rides:,}")
            
            with col2:
                days_active = df["date"].nunique()
                st.metric("Days Analyzed", days_active)
            
            with col3:
                avg_daily = total_rides / days_active if days_active > 0 else 0
                st.metric("Avg Daily Rides", f"{avg_daily:,.0f}")
            
            with col4:
                hour_counts = df.groupby("hour").size()
                if len(hour_counts) > 0:
                    peak_hour = hour_counts.idxmax()
                    st.metric("Peak Hour", f"{peak_hour}:00")
                else:
                    st.metric("Peak Hour", "N/A")
            
            st.plotly_chart(create_map(df), use_container_width=True)
        
        with tab2:
            st.subheader("Demand Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(create_hourly_chart(df), use_container_width=True)
            
            with col2:
                st.plotly_chart(create_weekday_comparison(df), use_container_width=True)
            
            col3, col4 = st.columns(2)
            
            with col3:
                st.plotly_chart(create_daily_trend(df), use_container_width=True)
            
            with col4:
                st.plotly_chart(create_heatmap(df), use_container_width=True)
        
        with tab3:
            st.subheader("Demand Forecasting")
            
            with st.spinner("Generating forecast..."):
                ts_df = prepare_forecast_data(df, freq="H")
                forecast_df = get_forecast(df, model_type="prophet", periods=forecast_hours)
                
                history_sample = ts_df.tail(100)
            
            st.plotly_chart(create_forecast_chart(history_sample, forecast_df), use_container_width=True)
            
            st.subheader("Forecast Details")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_forecast = forecast_df["predicted_demand"].mean()
                st.metric("Avg Predicted Demand", f"{avg_forecast:,.0f}")
            
            with col2:
                peak_forecast = forecast_df["predicted_demand"].max()
                peak_time = forecast_df.loc[forecast_df["predicted_demand"].idxmax(), "datetime"]
                st.metric("Peak Forecasted Demand", f"{peak_forecast:,.0f}")
            
            with col3:
                min_forecast = forecast_df["predicted_demand"].min()
                st.metric("Min Forecasted Demand", f"{min_forecast:,.0f}")
            
            st.dataframe(
                forecast_df.style.format({
                    "predicted_demand": "{:.0f}",
                    "lower_bound": "{:.0f}",
                    "upper_bound": "{:.0f}"
                }),
                use_container_width=True
            )
        
        with tab4:
            st.subheader("Business Insights")
            
            with st.spinner("Analyzing data..."):
                insights = get_all_insights(df)
            
            for insight in insights["business_insights"]:
                st.markdown(f"""
                <div class="insight-box">
                    <strong>💡</strong> {insight}
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("Key Metrics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("##### Peak Hours Analysis")
                peak_info = insights["peak_hours"]
                if peak_info["morning_peak"]:
                    st.write(f"🌅 **Morning Rush:** {', '.join([f'{h}:00' for h in peak_info['morning_peak']])}")
                if peak_info["evening_peak"]:
                    st.write(f"🌆 **Evening Rush:** {', '.join([f'{h}:00' for h in peak_info['evening_peak']])}")
            
            with col2:
                st.markdown("##### Weekend vs Weekday")
                ww_stats = insights["weekend_vs_weekday"]
                st.write(f"Weekday Avg: **{ww_stats['weekday_daily_avg']:,.0f}** rides/day")
                st.write(f"Weekend Avg: **{ww_stats['weekend_daily_avg']:,.0f}** rides/day")
                change = ww_stats['weekend_change_pct']
                direction = "↑" if change > 0 else "↓"
                st.write(f"Change: **{direction} {abs(change):.1f}%**")
            
            st.markdown("---")
            st.subheader("Top Demand Locations")
            
            top_locations = insights["location_insights"]["top_locations"][:10]
            if top_locations:
                loc_df = pd.DataFrame(top_locations)
                loc_df = loc_df[["lat", "lon", "pickup_count"]]
                loc_df.columns = ["Latitude", "Longitude", "Pickup Count"]
                st.dataframe(loc_df, use_container_width=True)
                
                st.write(f"📍 Top 20 locations generate **{insights['location_insights']['top_20_locations_pct']}%** of total rides")
        
    except FileNotFoundError as e:
        st.error(f"Error: {e}")
        st.info("Please ensure the data directory contains Uber pickup CSV files.")
    except Exception as e:
        st.error(f"An error occurred: {e}")
        st.exception(e)


if __name__ == "__main__":
    main()
