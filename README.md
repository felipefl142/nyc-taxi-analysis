# NYC Yellow Taxi Fare Analysis

PySpark-based analysis of ~30 million NYC Yellow Taxi trips (Oct–Dec 2023) with ML fare prediction and a live Streamlit dashboard.

## Problem Statement

Predict taxi fare amounts using trip characteristics (pickup/dropoff zones, time of day, distance, passenger count). This project demonstrates large-scale data processing with PySpark, ML model training with both Spark MLlib and XGBoost, and deployment of a lightweight prediction dashboard.

## Methodology

1. **Data Ingestion**: 3 monthly Parquet files (~30M trips) from [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
2. **Data Cleaning**: Filter invalid records, compute derived columns (duration, speed), join with taxi zone lookup
3. **EDA**: Temporal patterns, spatial analysis, fare/distance distributions (all via PySpark)
4. **Feature Engineering**: Temporal (cyclical encoding), location (airport flags), zone-level aggregates (window functions), with leakage-aware temporal split
5. **Model Training**:
   - PySpark MLlib: LinearRegression, GBTRegressor, RandomForestRegressor
   - sklearn: XGBoost, LightGBM, RandomForest (for deployment)
6. **Evaluation**: Residual analysis, error by segment (hour, borough, distance, airport)
7. **Deployment**: Self-contained Streamlit app with live fare prediction

## Key Results

| Metric | Value |
|--------|-------|
| Target | `log1p(fare_amount)` |
| Train/Test Split | Temporal (cutoff: Dec 15, 2023) |
| Best Model | XGBoost |

## Dashboard

The Streamlit dashboard has three tabs:
- **EDA**: KPI metrics, hourly patterns, heatmaps, borough breakdown, fare distributions, top routes, zone density map
- **Model Performance**: RMSE/MAE/MAPE/R² metrics, actual vs predicted scatter, residual distribution, feature importance, error by segment
- **Fare Prediction**: Select pickup/dropoff zones, date/time, passengers → get predicted fare

## Project Structure

```
nyc-taxi-analysis/
├── CLAUDE.md
├── README.md
├── requirements.txt              # Dev (includes pyspark)
├── data/                         # Not in git
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda_spark.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training_spark.ipynb
│   ├── 06_model_training_sklearn.ipynb
│   ├── 07_model_evaluation.ipynb
│   └── 08_export_for_deployment.ipynb
├── models/                       # Not in git
├── figures/
└── app/                          # Self-contained for Streamlit Cloud
    ├── streamlit_dashboard.py
    ├── requirements.txt          # Lightweight (no pyspark)
    ├── .streamlit/config.toml
    ├── models/                   # Copied joblib artifacts
    ├── data/                     # Pre-aggregated parquets
    └── assets/taxi_zones.geojson
```

## Reproduction

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run notebooks in order (01 → 08)
jupyter lab

# 3. Run dashboard locally
streamlit run app/streamlit_dashboard.py
```

## Tech Stack

- **Data Processing**: PySpark 3.5
- **ML**: PySpark MLlib, XGBoost, LightGBM, scikit-learn
- **Dashboard**: Streamlit, Plotly, PyDeck
- **Data**: NYC TLC Trip Record Data
