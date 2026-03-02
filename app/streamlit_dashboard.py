"""
NYC Yellow Taxi Fare Analysis Dashboard
Run: streamlit run app/streamlit_dashboard.py
"""

import json
import math
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

# --- Page config ---
st.set_page_config(
    page_title="NYC Taxi Fare Analysis",
    page_icon="\U0001F695",
    layout="wide",
)

# --- Paths ---
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
MODELS_DIR = os.path.join(APP_DIR, "models")
ASSETS_DIR = os.path.join(APP_DIR, "assets")


# --- Data loading (cached) ---
@st.cache_data
def load_hourly_stats():
    path = os.path.join(DATA_DIR, "hourly_stats.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_hour_dow_stats():
    path = os.path.join(DATA_DIR, "hour_dow_stats.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_daily_stats():
    path = os.path.join(DATA_DIR, "daily_stats.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_zone_stats():
    path = os.path.join(DATA_DIR, "zone_stats.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_borough_stats():
    path = os.path.join(DATA_DIR, "borough_stats.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_top_routes():
    path = os.path.join(DATA_DIR, "top_routes.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_fare_sample():
    path = os.path.join(DATA_DIR, "fare_sample.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_eval_predictions():
    path = os.path.join(DATA_DIR, "eval_predictions.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_model_metrics():
    path = os.path.join(DATA_DIR, "model_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_feature_importance():
    path = os.path.join(DATA_DIR, "feature_importance.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_error_by_segment(segment):
    path = os.path.join(DATA_DIR, f"error_by_{segment}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_zone_pair_stats():
    path = os.path.join(DATA_DIR, "zone_pair_stats.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_zone_lookup():
    path = os.path.join(DATA_DIR, "taxi_zone_lookup.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


@st.cache_resource
def load_prediction_model():
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    prep_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    feat_path = os.path.join(MODELS_DIR, "feature_columns.joblib")
    num_path = os.path.join(MODELS_DIR, "numeric_features.joblib")
    cat_path = os.path.join(MODELS_DIR, "cat_features.joblib")

    if not all(os.path.exists(p) for p in [model_path, prep_path, feat_path]):
        return None, None, None, None, None

    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    feature_cols = joblib.load(feat_path)
    numeric_feats = joblib.load(num_path) if os.path.exists(num_path) else None
    cat_feats = joblib.load(cat_path) if os.path.exists(cat_path) else None

    return model, preprocessor, feature_cols, numeric_feats, cat_feats


# --- Title ---
st.title("\U0001F695 NYC Yellow Taxi Fare Analysis")
st.markdown("**Oct–Dec 2023 | ~30M Trips | PySpark + XGBoost**")

# --- Tabs ---
tab_eda, tab_model, tab_predict = st.tabs(
    ["Exploratory Data Analysis", "Model Performance", "Fare Prediction"]
)


# ============================================================================
# TAB 1: EDA
# ============================================================================
with tab_eda:
    st.header("Exploratory Data Analysis")

    hourly = load_hourly_stats()
    hour_dow = load_hour_dow_stats()
    daily = load_daily_stats()
    zones = load_zone_stats()
    boroughs = load_borough_stats()
    top_routes = load_top_routes()
    fare_sample = load_fare_sample()

    if hourly is None:
        st.warning(
            "No EDA data found. Please run notebooks 01-03 first to generate "
            "pre-aggregated data in `app/data/`."
        )
    else:
        # --- KPI row ---
        if daily is not None:
            total_trips = int(daily["trip_count"].sum())
            avg_daily_trips = int(daily["trip_count"].mean())
            total_revenue = daily["total_revenue"].sum()
            avg_fare = (
                (daily["avg_fare"] * daily["trip_count"]).sum() / total_trips
            )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("Total Trips", f"{total_trips:,}")
            with k2:
                st.metric("Avg Daily Trips", f"{avg_daily_trips:,}")
            with k3:
                st.metric("Total Revenue", f"${total_revenue:,.0f}")
            with k4:
                st.metric("Avg Fare", f"${avg_fare:.2f}")

        # --- Hourly Patterns ---
        with st.expander("Hourly Patterns", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                fig = px.line(
                    hourly, x="hour", y="trip_count",
                    title="Trip Count by Hour of Day",
                    labels={"hour": "Hour", "trip_count": "Number of Trips"},
                )
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                fig = px.line(
                    hourly, x="hour", y="avg_fare",
                    title="Average Fare by Hour of Day",
                    labels={"hour": "Hour", "avg_fare": "Average Fare ($)"},
                )
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)

        # --- Hour x Day-of-Week Heatmap ---
        if hour_dow is not None:
            with st.expander("Hour x Day-of-Week Heatmap"):
                heatmap_data = hour_dow.pivot(
                    index="day_of_week", columns="hour", values="trip_count"
                )
                day_labels = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
                fig = px.imshow(
                    heatmap_data,
                    labels=dict(x="Hour", y="Day of Week", color="Trips"),
                    y=day_labels,
                    title="Trip Count: Hour x Day of Week",
                    color_continuous_scale="YlOrRd",
                    aspect="auto",
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        # --- Daily Trends ---
        if daily is not None:
            with st.expander("Daily Trip Count"):
                fig = px.line(
                    daily, x="date", y="trip_count",
                    title="Daily Trip Count (Oct–Dec 2023)",
                    labels={"date": "Date", "trip_count": "Trips"},
                )
                fig.update_xaxes(rangeslider_visible=True)
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        # --- Borough Breakdown ---
        if boroughs is not None:
            with st.expander("Borough Breakdown"):
                fig = px.bar(
                    boroughs, x="pu_borough", y="trip_count",
                    title="Trip Count by Pickup Borough",
                    color="avg_fare",
                    labels={
                        "pu_borough": "Borough",
                        "trip_count": "Trips",
                        "avg_fare": "Avg Fare ($)",
                    },
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        # --- Fare Distribution ---
        if fare_sample is not None:
            with st.expander("Fare & Distance Distributions"):
                c1, c2 = st.columns(2)
                with c1:
                    fig = px.histogram(
                        fare_sample, x="fare_amount", nbins=100,
                        title="Fare Amount Distribution",
                        labels={"fare_amount": "Fare ($)"},
                    )
                    fig.update_layout(height=350, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    fig = px.histogram(
                        fare_sample, x="trip_distance", nbins=100,
                        title="Trip Distance Distribution",
                        labels={"trip_distance": "Distance (miles)"},
                    )
                    fig.update_layout(height=350, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                # Scatter
                scatter_sample = fare_sample.sample(
                    n=min(5000, len(fare_sample)), random_state=42
                )
                fig = px.scatter(
                    scatter_sample, x="trip_distance", y="fare_amount",
                    color="pu_borough", opacity=0.4,
                    title="Fare vs Distance by Borough",
                    labels={
                        "trip_distance": "Distance (miles)",
                        "fare_amount": "Fare ($)",
                    },
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        # --- Top Routes ---
        if top_routes is not None:
            with st.expander("Top 20 Routes"):
                if "route" not in top_routes.columns:
                    top_routes["route"] = (
                        top_routes["pu_zone"] + " \u2192 " + top_routes["do_zone"]
                    )
                fig = px.bar(
                    top_routes, x="trip_count", y="route",
                    orientation="h", color="avg_fare",
                    title="Top 20 Routes by Trip Count",
                    labels={
                        "trip_count": "Trips",
                        "route": "Route",
                        "avg_fare": "Avg Fare ($)",
                    },
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed"), height=600,
                )
                st.plotly_chart(fig, use_container_width=True)

        # --- Zone Density Map ---
        if zones is not None:
            with st.expander("Pickup Zone Density Map"):
                geojson_path = os.path.join(ASSETS_DIR, "taxi_zones.geojson")
                if os.path.exists(geojson_path):
                    with open(geojson_path) as f:
                        geojson = json.load(f)

                    # Match zone IDs to geojson features
                    zone_map = zones[["pu_location_id", "trip_count", "avg_fare"]].copy()
                    zone_map = zone_map.rename(columns={"pu_location_id": "LocationID"})

                    fig = px.choropleth_mapbox(
                        zone_map,
                        geojson=geojson,
                        locations="LocationID",
                        featureidkey="properties.LocationID",
                        color="trip_count",
                        color_continuous_scale="YlOrRd",
                        mapbox_style="carto-darkmatter",
                        center={"lat": 40.7128, "lon": -73.9560},
                        zoom=9.5,
                        opacity=0.7,
                        title="Pickup Density by Zone",
                        labels={"trip_count": "Trips", "LocationID": "Zone ID"},
                    )
                    fig.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info(
                        "GeoJSON not available. Run notebook 01 to download "
                        "taxi zone boundaries."
                    )


# ============================================================================
# TAB 2: MODEL PERFORMANCE
# ============================================================================
with tab_model:
    st.header("Model Performance")

    metrics = load_model_metrics()
    eval_preds = load_eval_predictions()
    feat_imp = load_feature_importance()

    if metrics is None and eval_preds is None:
        st.warning(
            "No model evaluation data found. Please run notebooks 06-07 first."
        )
    else:
        # --- KPI row ---
        if metrics:
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("RMSE", f"${metrics.get('rmse', 'N/A')}")
            with k2:
                st.metric("MAE", f"${metrics.get('mae', 'N/A')}")
            with k3:
                st.metric("MAPE", f"{metrics.get('mape', 'N/A')}%")
            with k4:
                st.metric("R\u00b2", f"{metrics.get('r2', 'N/A')}")

        # --- Actual vs Predicted ---
        if eval_preds is not None:
            with st.expander("Actual vs Predicted", expanded=True):
                sample = eval_preds.sample(
                    n=min(10000, len(eval_preds)), random_state=42
                )
                pred_col = "xgb_pred_fare"
                if pred_col not in sample.columns:
                    pred_col = [c for c in sample.columns if "pred_fare" in c][0]

                fig = px.scatter(
                    sample, x="fare_amount", y=pred_col, opacity=0.3,
                    title="Actual vs Predicted Fare",
                    labels={
                        "fare_amount": "Actual Fare ($)",
                        pred_col: "Predicted Fare ($)",
                    },
                )
                max_val = max(
                    sample["fare_amount"].max(), sample[pred_col].max()
                )
                fig.add_shape(
                    type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                    line=dict(color="red", dash="dash"),
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)

            # --- Residual Distribution ---
            with st.expander("Residual Distribution"):
                fig = px.histogram(
                    sample, x="residual", nbins=100,
                    title="Residual Distribution (Actual - Predicted)",
                    labels={"residual": "Residual ($)"},
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric(
                        "Mean Residual",
                        f"${eval_preds['residual'].mean():.2f}",
                    )
                with c2:
                    st.metric(
                        "Std Residual",
                        f"${eval_preds['residual'].std():.2f}",
                    )
                with c3:
                    st.metric(
                        "Median Abs Error",
                        f"${eval_preds['abs_error'].median():.2f}",
                    )

        # --- Feature Importance ---
        if feat_imp is not None:
            with st.expander("Feature Importance"):
                top_n = feat_imp.head(20)
                fig = px.bar(
                    top_n, x="importance", y="feature",
                    orientation="h",
                    title="Top 20 Feature Importances",
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed"), height=500,
                )
                st.plotly_chart(fig, use_container_width=True)

        # --- Error by Segment ---
        with st.expander("Error Analysis by Segment"):
            seg_tab1, seg_tab2, seg_tab3, seg_tab4 = st.tabs(
                ["By Hour", "By Borough", "By Distance", "Airport"]
            )

            with seg_tab1:
                err_hour = load_error_by_segment("hour")
                if err_hour is not None:
                    fig = px.bar(
                        err_hour, x="hour", y="mae",
                        title="MAE by Hour of Day",
                        labels={"hour": "Hour", "mae": "MAE ($)"},
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

            with seg_tab2:
                err_borough = load_error_by_segment("borough")
                if err_borough is not None:
                    fig = px.bar(
                        err_borough, x="pu_borough", y="mae",
                        color="mape",
                        title="MAE by Pickup Borough",
                        labels={
                            "pu_borough": "Borough",
                            "mae": "MAE ($)",
                            "mape": "MAPE %",
                        },
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

            with seg_tab3:
                err_dist = load_error_by_segment("distance")
                if err_dist is not None:
                    fig = px.bar(
                        err_dist, x="distance_bucket", y="mae",
                        text="count",
                        title="MAE by Distance Bucket",
                        labels={
                            "distance_bucket": "Distance",
                            "mae": "MAE ($)",
                        },
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

            with seg_tab4:
                err_airport = load_error_by_segment("airport")
                if err_airport is not None:
                    fig = px.bar(
                        err_airport, x="is_airport_trip", y="mae",
                        title="MAE: Airport vs Non-Airport Trips",
                        labels={
                            "is_airport_trip": "Trip Type",
                            "mae": "MAE ($)",
                        },
                        color="is_airport_trip",
                    )
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# TAB 3: FARE PREDICTION
# ============================================================================
with tab_predict:
    st.header("Live Fare Prediction")

    model, preprocessor, feature_cols, numeric_feats, cat_feats = (
        load_prediction_model()
    )
    zone_lookup = load_zone_lookup()
    zone_pairs = load_zone_pair_stats()

    if model is None:
        st.warning(
            "Model artifacts not found. Please run notebooks 06-08 first."
        )
    elif zone_lookup is None:
        st.warning("Zone lookup not found. Please run notebook 08 first.")
    else:
        # Build zone options: "Borough - Zone Name (ID)"
        zone_options = zone_lookup.copy()
        zone_options["label"] = (
            zone_options["Borough"]
            + " - "
            + zone_options["Zone"]
            + " ("
            + zone_options["LocationID"].astype(str)
            + ")"
        )
        zone_options = zone_options.sort_values("label")
        zone_dict = dict(
            zip(zone_options["label"], zone_options["LocationID"])
        )
        borough_dict = dict(
            zip(zone_options["LocationID"], zone_options["Borough"])
        )

        # --- Input form ---
        st.subheader("Trip Details")
        c1, c2 = st.columns(2)
        with c1:
            pu_label = st.selectbox(
                "Pickup Zone",
                list(zone_dict.keys()),
                index=list(zone_dict.keys()).index(
                    next(
                        (k for k, v in zone_dict.items() if v == 132),
                        list(zone_dict.keys())[0],
                    )
                ),
                key="pu_zone",
            )
        with c2:
            do_label = st.selectbox(
                "Dropoff Zone",
                list(zone_dict.keys()),
                index=list(zone_dict.keys()).index(
                    next(
                        (k for k, v in zone_dict.items() if v == 161),
                        list(zone_dict.keys())[0],
                    )
                ),
                key="do_zone",
            )

        pu_zone_id = zone_dict[pu_label]
        do_zone_id = zone_dict[do_label]
        pu_borough = borough_dict.get(pu_zone_id, "Unknown")
        do_borough = borough_dict.get(do_zone_id, "Unknown")

        c1, c2, c3 = st.columns(3)
        with c1:
            trip_date = st.date_input(
                "Trip Date", value=pd.Timestamp("2023-11-15").date()
            )
        with c2:
            trip_hour = st.slider("Pickup Hour", 0, 23, 14)
        with c3:
            passengers = st.number_input(
                "Passengers", min_value=1, max_value=6, value=2
            )

        # Estimate distance from zone-pair stats
        est_distance = 5.0  # fallback
        if zone_pairs is not None:
            pair = zone_pairs[
                (zone_pairs["pu_location_id"] == pu_zone_id)
                & (zone_pairs["do_location_id"] == do_zone_id)
            ]
            if len(pair) > 0:
                est_distance = pair.iloc[0]["avg_distance"]

        distance_input = st.number_input(
            "Trip Distance (miles) — auto-estimated from zone pair",
            min_value=0.1,
            max_value=100.0,
            value=round(float(est_distance), 1),
            step=0.5,
        )

        # --- Predict ---
        if st.button("Predict Fare", type="primary"):
            # Compute temporal features
            day_of_week = trip_date.isoweekday() % 7 + 1  # 1=Sun in Spark
            day_of_month = trip_date.day
            month = trip_date.month
            is_weekend = 1 if day_of_week in (1, 7) else 0
            is_rush_hour = (
                1 if (7 <= trip_hour <= 9) or (16 <= trip_hour <= 19) else 0
            )
            is_night = 1 if trip_hour >= 22 or trip_hour <= 5 else 0
            hour_sin = math.sin(2 * math.pi * trip_hour / 24)
            hour_cos = math.cos(2 * math.pi * trip_hour / 24)
            dow_sin = math.sin(2 * math.pi * day_of_week / 7)
            dow_cos = math.cos(2 * math.pi * day_of_week / 7)

            # Location features
            JFK, LGA, EWR = 132, 138, 1
            same_borough = 1 if pu_borough == do_borough else 0
            is_airport_pickup = 1 if pu_zone_id in (JFK, LGA, EWR) else 0
            is_airport_dropoff = 1 if do_zone_id in (JFK, LGA, EWR) else 0
            is_airport_trip = (
                1 if is_airport_pickup or is_airport_dropoff else 0
            )
            is_jfk = (
                1 if pu_zone_id == JFK or do_zone_id == JFK else 0
            )
            is_lga = (
                1 if pu_zone_id == LGA or do_zone_id == LGA else 0
            )

            # Zone aggregate features (use zone-pair stats as proxy)
            zone_avg_fare = 15.0
            zone_avg_distance = 3.0
            zone_avg_tip = 2.5
            zone_trip_count = 50000
            do_zone_avg_fare = 15.0
            do_zone_trip_count = 50000

            if zone_pairs is not None:
                pu_stats = zone_pairs[
                    zone_pairs["pu_location_id"] == pu_zone_id
                ]
                if len(pu_stats) > 0:
                    zone_avg_fare = pu_stats["avg_fare"].mean()
                    zone_avg_distance = pu_stats["avg_distance"].mean()
                    zone_trip_count = pu_stats["trip_count"].sum()
                    zone_avg_tip = zone_avg_fare * 0.15  # estimate

                do_stats = zone_pairs[
                    zone_pairs["do_location_id"] == do_zone_id
                ]
                if len(do_stats) > 0:
                    do_zone_avg_fare = do_stats["avg_fare"].mean()
                    do_zone_trip_count = do_stats["trip_count"].sum()

            input_data = pd.DataFrame(
                [
                    {
                        "trip_distance": distance_input,
                        "passenger_count": passengers,
                        "hour": trip_hour,
                        "day_of_week": day_of_week,
                        "day_of_month": day_of_month,
                        "month": month,
                        "is_weekend": is_weekend,
                        "is_rush_hour": is_rush_hour,
                        "is_night": is_night,
                        "hour_sin": hour_sin,
                        "hour_cos": hour_cos,
                        "dow_sin": dow_sin,
                        "dow_cos": dow_cos,
                        "same_borough": same_borough,
                        "is_airport_trip": is_airport_trip,
                        "is_jfk": is_jfk,
                        "is_lga": is_lga,
                        "is_airport_pickup": is_airport_pickup,
                        "is_airport_dropoff": is_airport_dropoff,
                        "zone_avg_fare": zone_avg_fare,
                        "zone_avg_distance": zone_avg_distance,
                        "zone_avg_tip": zone_avg_tip,
                        "zone_trip_count": zone_trip_count,
                        "do_zone_avg_fare": do_zone_avg_fare,
                        "do_zone_trip_count": do_zone_trip_count,
                        "pu_borough": pu_borough,
                        "do_borough": do_borough,
                    }
                ]
            )

            try:
                X_processed = preprocessor.transform(input_data[feature_cols])
                pred_log = model.predict(X_processed)[0]
                pred_fare = np.expm1(pred_log)

                # Display result
                st.markdown("---")
                r1, r2, r3 = st.columns(3)
                with r1:
                    st.metric(
                        "Predicted Fare",
                        f"${pred_fare:.2f}",
                    )
                with r2:
                    st.metric("Distance", f"{distance_input:.1f} mi")
                with r3:
                    est_total = pred_fare * 1.18  # rough: fare + tax + surcharges
                    st.metric(
                        "Est. Total (w/ tax)",
                        f"${est_total:.2f}",
                    )

                st.caption(
                    f"Route: {pu_label.split(' (')[0]} \u2192 "
                    f"{do_label.split(' (')[0]} | "
                    f"{trip_date.strftime('%a %b %d')} at {trip_hour}:00 | "
                    f"{passengers} passenger(s)"
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# --- Footer ---
st.markdown("---")
st.caption(
    "Built with PySpark, XGBoost, Streamlit & Plotly | "
    "Data: NYC TLC Trip Record Data (Oct\u2013Dec 2023)"
)
