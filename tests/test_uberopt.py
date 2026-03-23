"""Tests for the Ride Demand Analytics Platform."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from uberopt.features import (
    add_time_features,
    add_hour_bucket,
    add_peak_flags,
    engineer_features,
    create_hourly_demand,
    create_location_clusters
)
from uberopt.insights import (
    get_peak_hours,
    get_weekend_vs_weekday_stats,
    get_location_insights
)


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    dates = pd.date_range("2014-04-01", periods=100, freq="h")
    df = pd.DataFrame({
        "datetime": dates,
        "lat": np.random.uniform(40.7, 40.8, 100),
        "lon": np.random.uniform(-74.0, -73.9, 100),
        "base": np.random.choice(["B02512", "B02598"], 100)
    })
    return df


class TestFeatureEngineering:
    """Test feature engineering functions."""
    
    def test_add_time_features(self, sample_df):
        """Test time feature extraction."""
        result = add_time_features(sample_df)
        
        assert "hour" in result.columns
        assert "day" in result.columns
        assert "weekday" in result.columns
        assert "month" in result.columns
        assert "is_weekend" in result.columns
        assert result["is_weekend"].isin([0, 1]).all()
    
    def test_add_hour_bucket(self, sample_df):
        """Test hour bucket creation."""
        df_with_time = add_time_features(sample_df)
        result = add_hour_bucket(df_with_time)
        
        assert "hour_bucket" in result.columns
        assert result["hour_bucket"].isin(["morning", "midday", "evening", "night"]).all()
    
    def test_add_peak_flags(self, sample_df):
        """Test peak hour flagging."""
        df_with_time = add_time_features(sample_df)
        result = add_peak_flags(df_with_time)
        
        assert "is_peak_hour" in result.columns
        assert "is_peak_period" in result.columns
        assert result["is_peak_hour"].isin([0, 1]).all()
    
    def test_engineer_features(self, sample_df):
        """Test complete feature engineering pipeline."""
        result = engineer_features(sample_df)
        
        expected_cols = ["hour", "day", "weekday", "month", "is_weekend", 
                        "hour_bucket", "is_peak_hour", "is_peak_period"]
        
        for col in expected_cols:
            assert col in result.columns


class TestCreateAggregations:
    """Test data aggregation functions."""
    
    def test_create_hourly_demand(self, sample_df):
        """Test hourly demand aggregation."""
        result = create_hourly_demand(sample_df)
        
        assert "datetime" in result.columns
        assert "demand_count" in result.columns
        assert len(result) > 0
    
    def test_create_location_clusters(self, sample_df):
        """Test location clustering."""
        result = create_location_clusters(sample_df)
        
        assert "zone" in result.columns
        assert result["zone"].nunique() > 0


class TestInsights:
    """Test business insights generation."""
    
    def test_get_peak_hours(self, sample_df):
        """Test peak hours analysis."""
        df = engineer_features(sample_df)
        result = get_peak_hours(df)
        
        assert "all_peak_hours" in result
        assert "morning_peak" in result
        assert "evening_peak" in result
        assert isinstance(result["all_peak_hours"], list)
    
    def test_get_weekend_vs_weekday_stats(self, sample_df):
        """Test weekend/weekday comparison."""
        df = engineer_features(sample_df)
        result = get_weekend_vs_weekday_stats(df)
        
        assert "weekday_daily_avg" in result
        assert "weekend_daily_avg" in result
        assert result["weekday_daily_avg"] >= 0
    
    def test_get_location_insights(self, sample_df):
        """Test location insights."""
        result = get_location_insights(sample_df)
        
        assert "top_locations" in result
        assert "total_zones" in result
        assert result["total_zones"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
