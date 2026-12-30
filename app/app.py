import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from src.aqi_converter import get_personalized_advisory, pm25_to_aqi

MODELS_DIR = os.path.join(ROOT_DIR, "models")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")

HORIZONS = [1, 6, 12, 24]
SEQ_LEN = 24
CITY_COORDS = {
    "Chattogram": (22.3569, 91.7832),
    "Dhaka": (23.8103, 90.4125),
    "Rajshahi": (24.3745, 88.6042),
    "Sylhet": (24.8949, 91.8687),
}
CITIES = list(CITY_COORDS.keys())
PROFILES = ["General Public", "Asthma / Respiratory", "Children & Elderly", "Outdoor Athlete"]

st.set_page_config(
    page_title="Urban Air Quality Forecaster (BD)",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(os.path.join(MODELS_DIR, "robust_scaler.joblib"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.joblib"))
    xgb_models = {h: joblib.load(os.path.join(MODELS_DIR, f"xgb_{h}h.joblib")) for h in HORIZONS}
    ridge_models = {h: joblib.load(os.path.join(MODELS_DIR, f"ridge_{h}h.joblib")) for h in HORIZONS}

    lstm_model = None
    lstm_path = os.path.join(MODELS_DIR, "lstm_multihorizon.keras")
    if os.path.exists(lstm_path):
        try:
            import tensorflow as tf
            lstm_model = tf.keras.models.load_model(lstm_path)
        except Exception:
            lstm_model = None

    explainer_24h = shap.TreeExplainer(xgb_models[24])
    return scaler, feature_cols, xgb_models, ridge_models, lstm_model, explainer_24h


@st.cache_data
def load_data():
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test_scaled.csv"))
    bench_df = pd.read_csv(os.path.join(REPORTS_DIR, "benchmark_metrics.csv"))
    cls_path = os.path.join(REPORTS_DIR, "classification_metrics_aqi.csv")
    cls_df = pd.read_csv(cls_path) if os.path.exists(cls_path) else pd.DataFrame()
    return test_df, bench_df, cls_df


def predict_for_city(city_name: str, mode: str, scaler, feature_cols, xgb_models, ridge_models, lstm_model, test_df, wind_delta=0.0, humidity_delta=0.0, rain_override=None):
    city_col = f"city_{city_name}"
    city_rows = test_df[test_df[city_col] > 0].copy() if city_col in test_df.columns else test_df.copy()
    latest_seq_df = city_rows.iloc[-SEQ_LEN:].copy()
    latest_scaled = city_rows.iloc[-1:].copy()

    raw_vals = scaler.inverse_transform(latest_scaled[feature_cols])[0]
    row_dict = dict(zip(feature_cols, raw_vals))

    sim_dict = row_dict.copy()
    sim_dict["wind_speed_10m"] = max(0.0, row_dict["wind_speed_10m"] + wind_delta)
    sim_dict["stagnation_index"] = 1.0 / (sim_dict["wind_speed_10m"] + 0.1)
    sim_dict["relative_humidity_2m"] = float(np.clip(row_dict["relative_humidity_2m"] + humidity_delta, 0.0, 100.0))
    if rain_override is not None:
        sim_dict["precipitation"] = float(rain_override)

    sim_df_raw = pd.DataFrame([sim_dict])[feature_cols]
    sim_df_scaled = pd.DataFrame(scaler.transform(sim_df_raw), columns=feature_cols)
    base_df_scaled = latest_scaled[feature_cols]

    lstm_base_preds, lstm_sim_preds = None, None
    if lstm_model is not None and len(latest_seq_df) == SEQ_LEN:
        seq_base = latest_seq_df[feature_cols].values.astype(np.float32)
        seq_sim = seq_base.copy()
        seq_sim[-1] = sim_df_scaled.values[0].astype(np.float32)
        lstm_base_preds = np.clip(lstm_model.predict(seq_base[None, :, :], verbose=0)[0], 0, None)
        lstm_sim_preds = np.clip(lstm_model.predict(seq_sim[None, :, :], verbose=0)[0], 0, None)

    results = {}
    for idx, h in enumerate(HORIZONS):
        if mode == "Auto (Best per Horizon)":
            if h == 24 and lstm_base_preds is not None:
                model_used = "LSTM"
                base_pred = float(lstm_base_preds[idx])
                sim_pred = float(lstm_sim_preds[idx])
            else:
                model_used = "XGBoost"
                base_pred = max(0.0, float(xgb_models[h].predict(base_df_scaled)[0]))
                sim_pred = max(0.0, float(xgb_models[h].predict(sim_df_scaled)[0]))
        elif mode == "Ridge":
            model_used = "Ridge"
            base_pred = max(0.0, float(ridge_models[h].predict(base_df_scaled)[0]))
            sim_pred = max(0.0, float(ridge_models[h].predict(sim_df_scaled)[0]))
        else:
            model_used = "XGBoost"
            base_pred = max(0.0, float(xgb_models[h].predict(base_df_scaled)[0]))
            sim_pred = max(0.0, float(xgb_models[h].predict(sim_df_scaled)[0]))

        results[h] = {
            "model_used": model_used,
            "base_pred": base_pred,
            "sim_pred": sim_pred,
        }

    return results, row_dict, sim_df_scaled


scaler, feature_cols, xgb_models, ridge_models, lstm_model, explainer_24h = load_artifacts()
test_df, bench_df, cls_df = load_data()

st.title("Explainable Urban Air Quality Forecasting & Health Advisory System")
st.caption("Multi-horizon PM2.5 forecasting (+1h to +24h), US EPA AQI guidance, interactive Bangladesh map, and SHAP explainability")

st.sidebar.header("Forecast Controls")
selected_city = st.sidebar.selectbox("Select City", CITIES, index=1)
model_mode = st.sidebar.radio(
    "Model Selection",
    ["Auto (Best per Horizon)", "XGBoost", "Ridge"],
    help="Auto routes +1h/+6h/+12h to XGBoost and +24h to LSTM based on 2026 holdout MAE.",
)
health_profile = st.sidebar.selectbox("Personalized Health Profile", PROFILES, index=0)

city_col = f"city_{selected_city}"
city_rows = test_df[test_df[city_col] > 0].copy() if city_col in test_df.columns else test_df.copy()
latest_raw = dict(zip(feature_cols, scaler.inverse_transform(city_rows.iloc[-1:][feature_cols])[0]))

st.sidebar.subheader("Weather What-If Simulator")
wind_delta = st.sidebar.slider("Wind Speed Adjustment (km/h)", -10.0, 20.0, 0.0, 0.5)
humidity_delta = st.sidebar.slider("Humidity Adjustment (%)", -30.0, 30.0, 0.0, 1.0)
rain_override = st.sidebar.slider(
    "Precipitation (mm)",
    0.0,
    20.0,
    float(max(0.0, latest_raw.get("precipitation", 0.0))),
    0.5,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Forecast & What-If Simulator",
    "Bangladesh AQI Map",
    "Model Benchmarking & Diagnostics",
    "SHAP Explainability",
])

with tab1:
    city_results, row_dict, sim_df_scaled = predict_for_city(
        selected_city, model_mode, scaler, feature_cols, xgb_models, ridge_models, lstm_model, test_df,
        wind_delta=wind_delta, humidity_delta=humidity_delta, rain_override=rain_override
    )

    st.subheader(f"Multi-Horizon Forecast for {selected_city}")
    cols = st.columns(4)
    chart_data = []

    for i, h in enumerate(HORIZONS):
        r = city_results[h]
        base_pred = r["base_pred"]
        sim_pred = r["sim_pred"]
        aqi, cat, color, advisory = pm25_to_aqi(sim_pred)
        delta_pm = sim_pred - base_pred
        text_color = "#000" if color in ("#00E400", "#FFFF00", "#FF7E00") else "#FFF"

        with cols[i]:
            st.metric(
                label=f"+{h}h PM2.5 ({r['model_used']})",
                value=f"{sim_pred:.1f} µg/m³",
                delta=f"{delta_pm:+.1f} vs baseline",
                delta_color="inverse",
            )
            st.markdown(
                f"<div style='background-color:{color};padding:8px;border-radius:6px;color:{text_color};font-weight:bold;text-align:center;'>"
                f"AQI {aqi} — {cat}</div>",
                unsafe_allow_html=True,
            )
            st.caption(advisory)

        chart_data.append({"Horizon": f"+{h}h", "Baseline PM2.5": base_pred, "Simulated PM2.5": sim_pred})

    aqi_24, cat_24, _, _ = pm25_to_aqi(city_results[24]["sim_pred"])
    tips = get_personalized_advisory(aqi_24, health_profile)
    st.markdown(f"### Personalized Health Advisory — **{health_profile}** (based on +24h AQI {aqi_24}: {cat_24})")
    t1, t2, t3 = st.columns(3)
    t1.info(f"**Mask:** {tips['mask']}")
    t2.info(f"**Outdoor Activity:** {tips['workout']}")
    t3.info(f"**Ventilation:** {tips['ventilation']}")

    fig = go.Figure()
    cdf = pd.DataFrame(chart_data)
    fig.add_trace(go.Scatter(x=cdf["Horizon"], y=cdf["Baseline PM2.5"], mode="lines+markers", name="Baseline Forecast"))
    fig.add_trace(go.Scatter(x=cdf["Horizon"], y=cdf["Simulated PM2.5"], mode="lines+markers", name="What-If Forecast", line=dict(dash="dash")))
    fig.update_layout(title=f"PM2.5 Trajectory Comparison — {selected_city}", yaxis_title="PM2.5 (µg/m³)", xaxis_title="Forecast Horizon")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"### Local SHAP Explanation — Why is {selected_city} at this +24h Forecast?")
    st.caption("Showing exact feature contributions (XGBoost +24h surrogate explanation for the active What-If scenario).")
    local_shap = explainer_24h(sim_df_scaled)
    fig_wf = plt.figure(figsize=(9, 4.8))
    shap.plots.waterfall(local_shap[0], max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig_wf, clear_figure=True)

with tab2:
    st.subheader("Interactive Bangladesh City Air Quality Map (+24h Forecast)")
    map_rows = []
    for city in CITIES:
        lat, lon = CITY_COORDS[city]
        res, _, _ = predict_for_city(city, model_mode, scaler, feature_cols, xgb_models, ridge_models, lstm_model, test_df)
        pm_24 = res[24]["sim_pred"]
        aqi_c, cat_c, color_c, _ = pm25_to_aqi(pm_24)
        map_rows.append({
            "City": city,
            "lat": lat,
            "lon": lon,
            "PM2.5 (µg/m³)": round(pm_24, 1),
            "US EPA AQI": aqi_c,
            "Category": cat_c,
            "Color": color_c,
            "Model": res[24]["model_used"],
            "Size": max(14, aqi_c / 4),
        })

    map_df = pd.DataFrame(map_rows)
    fig_map = px.scatter_map(
        map_df,
        lat="lat",
        lon="lon",
        hover_name="City",
        hover_data={"lat": False, "lon": False, "PM2.5 (µg/m³)": True, "US EPA AQI": True, "Category": True, "Model": True, "Size": False},
        color="Category",
        color_discrete_map={
            "Good": "#00E400",
            "Moderate": "#FFFF00",
            "Unhealthy for Sensitive Groups": "#FF7E00",
            "Unhealthy": "#FF0000",
            "Very Unhealthy": "#8F3F97",
            "Hazardous": "#7E0023",
        },
        size="Size",
        size_max=28,
        zoom=6,
        center={"lat": 23.8103, "lon": 90.3563},
        map_style="open-street-map",
        title="Forecasted +24h AQI Across Four Major Bangladeshi Cities",
    )
    fig_map.update_layout(height=520, margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig_map, use_container_width=True)
    st.dataframe(map_df[["City", "PM2.5 (µg/m³)", "US EPA AQI", "Category", "Model"]], use_container_width=True)

with tab3:
    st.subheader("Regression Benchmark Metrics (2026 Holdout Test Set)")
    st.dataframe(bench_df, use_container_width=True)

    fig_mae = px.bar(bench_df, x="Horizon", y="MAE", color="Model", barmode="group", title="MAE by Model and Horizon (Lower is Better)")
    st.plotly_chart(fig_mae, use_container_width=True)

    if not cls_df.empty:
        st.subheader("US EPA AQI Classification Metrics")
        st.dataframe(cls_df, use_container_width=True)

    for fname, caption in [
        ("fig1_benchmark_comparison.png", "Benchmark Comparison (MAE, RMSE, R²)"),
        ("fig2_actual_vs_predicted.png", "Actual vs. Predicted Trajectory & Scatter Plot"),
        ("fig3_confusion_matrix_aqi.png", "US EPA AQI Confusion Matrices (+1h & +24h XGBoost)"),
        ("fig4_lstm_training_curve.png", "LSTM Training vs. Validation Loss Curve"),
    ]:
        fpath = os.path.join(REPORTS_DIR, fname)
        if os.path.exists(fpath):
            st.image(fpath, caption=caption, use_container_width=True)

with tab4:
    st.subheader("Global Feature Importance (SHAP Summary — +24h XGBoost)")
    shap_path = os.path.join(REPORTS_DIR, "shap_summary_24h.png")
    if os.path.exists(shap_path):
        st.image(shap_path, use_container_width=True)
    else:
        st.warning("SHAP plot not found in reports/. Run 02_model_training_and_shap.ipynb first.")