# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NYC Yellow Taxi fare prediction project using PySpark for data processing (~30M trips, Oct–Dec 2023) and XGBoost for deployment. Trains ML models with both PySpark MLlib and sklearn/XGBoost, and deploys a live fare prediction dashboard on Streamlit Cloud.

## Commands

```bash
# Activate virtual environment
source .venv/bin/activate

# Run notebooks
jupyter lab

# Run Streamlit dashboard locally
streamlit run app/streamlit_dashboard.py

# Execute a notebook from CLI
.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/XX_name.ipynb
```

## Architecture

### Data Pipeline

NYC TLC Parquets (`data/raw/`) → PySpark cleaning (NB02) → Feature engineering (NB04) → Spark ML training (NB05) + sklearn training (NB06) → Evaluation (NB07) → Export to `app/` (NB08) → Streamlit dashboard

### Notebook Sequence (must run in order)

- **01**: Data ingestion — download 3 monthly Parquets + zone lookup + GeoJSON
- **02**: Data cleaning — filter invalid records, compute derived columns, join zones
- **03**: EDA — temporal/spatial analysis, export pre-aggregated data to `app/data/`
- **04**: Feature engineering — temporal, location, zone aggregates, train/test split
- **05**: PySpark MLlib — LinearRegression, GBTRegressor, RandomForestRegressor
- **06**: sklearn/XGBoost — XGBoost, LightGBM, RandomForest; saves joblib artifacts
- **07**: Model evaluation — residuals, feature importance, error by segment
- **08**: Export for deployment — copy artifacts to `app/`, zone-pair stats, smoke test

### Key Data Splits

- **Training**: 2023-10-01 to 2023-12-14
- **Test**: 2023-12-15 to 2023-12-31

### Model Artifacts

- Spark ML models: `models/spark_{lr,gbt,rf}/` (not portable)
- Deployment models: `models/best_model.joblib`, `models/preprocessor.joblib`
- Feature metadata: `models/{feature_columns,numeric_features,cat_features}.joblib`

### Streamlit Dashboard (`app/streamlit_dashboard.py`)

Self-contained `app/` directory with own `requirements.txt` (no PySpark). Three tabs: EDA visualizations, model performance, live fare prediction. Uses pre-aggregated parquets and joblib model artifacts.

## Key Technical Conventions

- **Target transform**: `log1p(fare_amount)` — invert with `expm1`
- **Leakage prevention**: temporal train/test split first (cutoff 2023-12-15); zone aggregates computed from training data only
- **Deployment model**: XGBoost joblib (Spark ML models aren't portable to Streamlit Cloud)
- **Trip distance in prediction tab**: zone-pair historical average, user-overridable
- **Dashboard data**: pre-aggregated small parquets avoid needing Spark or 30M rows on Streamlit Cloud
- **Airport zone IDs**: JFK=132, LGA=138, EWR=1
