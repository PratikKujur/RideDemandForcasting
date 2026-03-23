# Ride Demand Forecasting & Analytics Platform

A comprehensive analytics platform for analyzing Uber ride demand patterns, forecasting future demand, and generating actionable business insights for ride-sharing companies.

## Features

### Data Processing
- **Multi-source data loading**: Load and combine Uber pickup data from multiple CSV files
- **Data cleaning**: Handle missing values, invalid coordinates, and outliers
- **NYC boundary filtering**: Automatic filtering of coordinates within NYC limits

### Feature Engineering
- **Time-based features**: Hour, day, weekday, month, year extraction
- **Peak hour detection**: Automatic identification of peak demand periods
- **Hour buckets**: Categorize rides into morning/midday/evening/night periods
- **Weekend flagging**: Distinguish weekday vs weekend patterns
- **Location clustering**: Grid-based zone creation for geographic analysis

### Exploratory Data Analysis
- **Hourly demand patterns**: Visualize average rides per hour
- **Weekday vs weekend comparison**: Compare demand patterns across days
- **Daily trend analysis**: Track demand over time
- **Heatmap visualization**: Hour vs weekday demand heatmap
- **Monthly trends**: Analyze seasonal variations
- **Pickup density maps**: Interactive geographic visualizations

### Demand Forecasting
- **Prophet model**: Facebook's Prophet for time series forecasting with seasonality
- **ARIMA model**: Traditional ARIMA for time series analysis
- **Moving Average**: Simple baseline forecasting method
- **Confidence intervals**: Quantified forecast uncertainty
- **Configurable horizon**: Forecast 12-72 hours ahead

### Business Insights
- **Peak hours analysis**: Identify morning and evening rush hours
- **Weekend vs weekday comparison**: Quantify demand differences
- **Location insights**: Identify high-demand zones and concentration
- **Temporal patterns**: Analyze peak vs non-peak period dynamics
- **Actionable recommendations**: Generate business-ready insights

### Dashboard (Streamlit)
- **Interactive filters**: Adjust sample size, forecast horizon
- **Real-time visualizations**: Dynamic charts that update with data
- **Multiple tabs**: Organized views for overview, analysis, forecasts, insights
- **Density maps**: Interactive pickup location visualization
- **Forecast comparison**: Historical vs predicted demand charts

## Project Structure

```
uberOpt/
├── app.py                      # Streamlit dashboard application
├── cli.py                      # Command-line interface tool
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project configuration
│
├── src/uberopt/               # Main package
│   ├── __init__.py
│   ├── data_loader.py         # Data loading & cleaning
│   ├── features.py            # Feature engineering
│   ├── eda.py                 # EDA visualizations
│   ├── forecast.py            # Time series forecasting
│   └── insights.py            # Business insights generation
│
├── tests/                      # Unit tests
│   └── test_uberopt.py        # Test suite (9 tests)
│
├── data/                       # Data directory
│   └── archive/               # Uber pickup CSV files
│       ├── uber-raw-data-apr14.csv
│       ├── uber-raw-data-may14.csv
│       └── ...
│
└── output/                     # Generated output
    ├── hourly_demand.png      # EDA visualizations
    ├── daily_trend.png
    ├── heatmap.png
    ├── forecast.csv           # Forecast results
    └── ...
```

## Installation

### Prerequisites
- Python 3.11 or higher
- pip or conda

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd uberOpt
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or install with extras:
   ```bash
   pip install -e .
   pip install pytest black ruff  # dev dependencies
   ```

## How to Run

### Option 1: Streamlit Dashboard (Recommended)

Start the interactive web dashboard:

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

**Dashboard Features:**
- Configure data path and sample size in the sidebar
- View overview metrics and pickup density map
- Explore demand patterns across different time dimensions
- Generate forecasts with adjustable horizons
- View generated business insights

### Option 2: Command-Line Interface

Run analysis from the terminal:

```bash
# Basic analysis with 50k sample
python cli.py data/archive

# Full analysis with 500k sample and forecasting
python cli.py data/archive --sample 500000 --forecast --output output

# Custom forecast horizon (72 hours)
python cli.py data/archive --sample 100000 --forecast --hours 72
```

**CLI Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `data_dir` | Path to data directory | (required) |
| `--sample` | Number of records to load | All |
| `--output` | Output directory | `output` |
| `--forecast` | Run forecasting | False |
| `--hours` | Forecast horizon | 48 |

### Option 3: As a Python Module

Use the library in your own code:

```python
import sys
sys.path.insert(0, 'src')

from uberopt.data_loader import load_and_clean
from uberopt.features import engineer_features, create_hourly_demand
from uberopt.forecast import get_forecast
from uberopt.insights import get_all_insights

# Load and process data
df = load_and_clean('data/archive', sample_size=100000)
df = engineer_features(df)

# Get insights
insights = get_all_insights(df)
for insight in insights['business_insights']:
    print(f"• {insight}")

# Generate forecast
forecast = get_forecast(df, model_type='prophet', periods=24)
```

## Running Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_uberopt.py::TestFeatureEngineering::test_add_time_features PASSED
tests/test_uberopt.py::TestFeatureEngineering::test_add_hour_bucket PASSED
tests/test_uberopt.py::TestFeatureEngineering::test_add_peak_flags PASSED
tests/test_uberopt.py::TestFeatureEngineering::test_engineer_features PASSED
tests/test_uberopt.py::TestCreateAggregations::test_create_hourly_demand PASSED
tests/test_uberopt.py::TestCreateAggregations::test_create_location_clusters PASSED
tests/test_uberopt.py::TestInsights::test_get_peak_hours PASSED
tests/test_uberopt.py::TestInsights::test_get_weekend_vs_weekday_stats PASSED
tests/test_uberopt.py::TestInsights::test_get_location_insights PASSED

9 passed
```

## Data Format

The platform expects Uber-style pickup data with these columns:

| Column | Description |
|--------|-------------|
| `Date/Time` | Pickup timestamp (MM/DD/YYYY HH:MM:SS) |
| `Lat` | Pickup latitude |
| `Lon` | Pickup longitude |
| `Base` | Dispatch base code (optional) |

Sample data from NYC Uber trips is included in `data/archive/`.

## Output Examples

### Business Insights
```
• Peak demand occurs during hours: 16:00, 17:00, 18:00, 19:00, 20:00, 21:00
• Evening rush: High demand between 16:00-21:00
• Weekend demand is 15.4% lower than weekdays
• Top 20 demand locations generate 0.76% of total rides
```

### Key Metrics
```
Peak Hours: 16:00-21:00
Weekday Avg: 683 rides/day
Weekend Avg: 578 rides/day
```

## Technologies Used

- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **matplotlib/seaborn**: Static visualizations
- **plotly**: Interactive visualizations
- **prophet**: Time series forecasting
- **statsmodels**: Statistical models
- **streamlit**: Web dashboard
- **scikit-learn**: Machine learning utilities

## License

MIT License
