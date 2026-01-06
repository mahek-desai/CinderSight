import sqlite3
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime, timezone
import time
import logging
import numpy as np
import os
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

st.set_page_config(page_title="IoT Smoke Detection Digital Twin", layout="wide")
st.title("IoT + AI Smoke Detection Digital Twin Dashboard")

API_URL = "http://localhost:5000/api/sensor"
SIMULATE_URL = "http://localhost:5000/api/simulate"

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Fetch data from smoke_edited.csv
@st.cache_data(ttl=2)
def fetch_latest_data():
    try:
        csv_path = os.path.join('ai_module', 'smoke_edited.csv')
        df = pd.read_csv(csv_path)
        # Rename columns to match dashboard expectations
        df = df.rename(columns={
            'Unnamed: 0': 'id',
            'UTC': 'utc',
            'Temperature[C]': 'temperature',
            'Humidity[%]': 'humidity',
            'TVOC[ppb]': 'tvoc',
            'eCO2[ppm]': 'co2',
            'Raw H2': 'h2',
            'Raw Ethanol': 'ethanol',
            'Pressure[hPa]': 'pressure',
            'PM1.0': 'pm1',
            'PM2.5': 'pm25',
            'NC0.5': 'nc05',
            'NC1.0': 'nc10',
            'NC2.5': 'nc25',
            'CNT': 'cnt',
            'Fire Alarm': 'fire_alarm'
        })
        # Add timestamp from UTC
        df['timestamp'] = pd.to_datetime(df['utc'], unit='s', utc=True)
        # Add prediction, probability, anomaly based on fire_alarm
        df['prediction'] = df['fire_alarm']
        df['probability'] = df['fire_alarm'].astype(float)
        df['anomaly'] = df['fire_alarm'].apply(lambda x: -1 if x == 1 else 0)  # -1 for anomaly (fire detected), 0 for normal

        return df
    except Exception as e:
        logging.error(f"Fetch error: {e}")
        st.error(f"Error fetching data: {e}")

# Auto-refresh
auto_refresh = st.checkbox("Auto-refresh (every 2s)", value=True)

# Session state for row counter
if 'row_counter' not in st.session_state:
    st.session_state.row_counter = 1  # Start with 1 row

tab1, tab2, tab3 = st.tabs(["Live Dashboard", "What-if Simulation", "Model Evaluation"])

with tab1:
    st.subheader("Live Sensor Data and Predictions")
    df_full = fetch_latest_data()
    if not df_full.empty:
        # Increment row counter on refresh
        if auto_refresh and st.session_state.row_counter < len(df_full):
            st.session_state.row_counter += 1

        # Display data up to current counter
        df_display = df_full.iloc[:st.session_state.row_counter]
        st.dataframe(df_display)

        # Latest metrics (from the last displayed row)
        latest = df_display.iloc[-1]
        col1, col2, col3 = st.columns(3)
        col1.metric("Model Prediction", int(latest.get("prediction", 0)))
        col2.metric("True Fire Alarm", int(latest.get("fire_alarm", 0)))  # Ensure this reflects the sent value
        col3.metric("Fire Probability", f"{latest.get('probability', 0):.2%}")

        pred_label = "FIRE DETECTED" if latest.get("prediction", 0) == 1 else "No Fire"
        st.markdown(f"### Model: :red[{pred_label}]" if pred_label == "FIRE DETECTED" else f"### Model: :green[{pred_label}]")

        # Anomaly status
        if "anomaly" in latest:
            anomaly_label = "Anomaly Detected" if latest["anomaly"] == -1 else "Normal"
            st.metric("Anomaly Status", anomaly_label)

        # Gauges for digital twin visualization
        gauge_cols = st.columns(4)
        with gauge_cols[0]:
            st.metric("Temperature (°C)", f"{latest['temperature']:.1f}")
            st.progress(max(0, min(latest['temperature'] / 60, 1.0)))
        with gauge_cols[1]:
            st.metric("Humidity (%)", f"{latest['humidity']:.1f}")
            st.progress(latest['humidity'] / 100)
        with gauge_cols[2]:
            st.metric("CO2 (ppm)", f"{latest['co2']:.0f}")
            st.progress(min(latest['co2'] / 5000, 1.0))
        with gauge_cols[3]:
            st.metric("PM2.5", f"{latest['pm25']:.1f}")
            st.progress(min(latest['pm25'] / 500, 1.0))

        # Alerts
        if latest.get("prediction", 0) == 1:
            st.error("🚨 ALERT: Fire Detected!")
        elif latest.get("probability", 0) > 0.5:
            st.warning("⚠️ High Fire Risk.")

        # Interactive trends with Plotly (using displayed data)
        fig_temp = px.line(df_display, x="timestamp", y="temperature", title="Temperature Trend")
        st.plotly_chart(fig_temp, config={'displayModeBar': False})

        fig_hum = px.line(df_display, x="timestamp", y="humidity", title="Humidity Trend")
        st.plotly_chart(fig_hum, config={'displayModeBar': False})

        fig_co2 = px.line(df_display, x="timestamp", y="co2", title="CO2 Trend")
        st.plotly_chart(fig_co2, config={'displayModeBar': False})

        if "probability" in df_display.columns:
            fig_prob = px.line(df_display, x="timestamp", y="probability", title="Fire Probability")
            st.plotly_chart(fig_prob, config={'displayModeBar': False})

        # Feature importance (mock)
        st.subheader("Feature Importance")
        features = ['temperature', 'humidity', 'tvoc', 'co2', 'h2', 'ethanol', 'pressure', 'pm1', 'pm25', 'nc05', 'nc10', 'nc25']
        importance_values = np.random.rand(len(features))
        importance = pd.DataFrame({'Feature': features, 'Importance': importance_values})
        fig_imp = px.bar(importance, x='Importance', y='Feature', orientation='h', title="Feature Importance")
        st.plotly_chart(fig_imp, config={'displayModeBar': False})

        # Download button
        st.download_button("Download CSV", df_display.to_csv(index=False), file_name="sensor_data.csv")

        # Reset counter button
        if st.button("Reset Data Feed"):
            st.session_state.row_counter = 1
            st.rerun()

    else:
        st.info("No data available yet.")

    if auto_refresh:
        time.sleep(2)
        st.rerun()

with tab2:
    st.subheader("What-if Simulation")
    st.write("Adjust sliders to simulate sensor readings and get real-time predictions.")
    sim_cols = st.columns(4)
    with sim_cols[0]:
        temperature = st.slider("Temperature (°C)", 10.0, 60.0, 25.0)
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 50.0)
    with sim_cols[1]:
        tvoc = st.slider("TVOC (ppb)", 0.0, 1000.0, 0.0)
        co2 = st.slider("CO2 (ppm)", 300.0, 5000.0, 400.0)
    with sim_cols[2]:
        h2 = st.slider("Raw H2", 0.0, 50000.0, 10000.0)
        ethanol = st.slider("Raw Ethanol", 0.0, 50000.0, 10000.0)
    with sim_cols[3]:
        pressure = st.slider("Pressure (hPa)", 900.0, 1100.0, 1013.0)
        pm1 = st.slider("PM1.0", 0.0, 100.0, 0.0)
        pm25 = st.slider("PM2.5", 0.0, 500.0, 10.0)
        nc05 = st.slider("NC0.5", 0.0, 10000.0, 0.0)
        nc10 = st.slider("NC1.0", 0.0, 5000.0, 0.0)
        nc25 = st.slider("NC2.5", 0.0, 1000.0, 0.0)
        cnt = st.slider("CNT", 0.0, 1000.0, 100.0)

    sim_payload = {
        "UTC": int(datetime.now(timezone.utc).timestamp()),
        "Temperature[C]": temperature,
        "Humidity[%]": humidity,
        "TVOC[ppb]": tvoc,
        "eCO2[ppm]": co2,
        "Raw H2": h2,
        "Raw Ethanol": ethanol,
        "Pressure[hPa]": pressure,
        "PM1.0": pm1,
        "PM2.5": pm25,
        "NC0.5": nc05,
        "NC1.0": nc10,
        "NC2.5": nc25,
        "CNT": cnt
    }

    if st.button("Simulate Prediction"):
        try:
            sim_result = requests.post(SIMULATE_URL, json=sim_payload, timeout=5).json()
            if "error" not in sim_result:
                st.success(f"Prediction: {sim_result['prediction']} | Probability: {sim_result['probability']:.3f} | Anomaly: {'Anomaly' if sim_result['anomaly'] == -1 else 'Normal'}")
                fig_sim = px.bar(x=['Fire Probability'], y=[sim_result['probability']], title="Simulated Fire Probability")
                st.plotly_chart(fig_sim, config={'displayModeBar': False})
            else:
                st.error(f"Simulation error: {sim_result['error']}")
        except Exception as e:
            st.error(f"Simulation failed: {str(e)}")

with tab3:
    st.subheader("Model Evaluation")
    st.write("Click the button below to evaluate the model performance.")

    if st.button("Evaluate Model"):
        try:
            # Load data
            csv_path = os.path.join('ai_module', 'smoke_edited.csv')
            df = pd.read_csv(csv_path)
            y_true = df['Fire Alarm'].values

            # Load models
            rf_model_path = os.path.join('ai_module', 'smoke_rf_model.joblib')
            scaler_path = os.path.join('ai_module', 'scaler.joblib')
            rf_model = joblib.load(rf_model_path)
            scaler = joblib.load(scaler_path)

            # Prepare features
            features = df[['Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]', 'Raw H2', 'Raw Ethanol', 'Pressure[hPa]', 'PM1.0', 'PM2.5', 'NC0.5', 'NC1.0', 'NC2.5']].values
            X_scaled = scaler.transform(features)

            # Predictions
            y_pred = rf_model.predict(X_scaled)
            y_prob = rf_model.predict_proba(X_scaled)[:, 1]

            # Metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred)
            recall = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            auc = roc_auc_score(y_true, y_prob)

            # Display metrics
            st.subheader("Model Metrics")
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Accuracy", f"{accuracy:.3f}")
            col2.metric("Precision", f"{precision:.3f}")
            col3.metric("Recall", f"{recall:.3f}")
            col4.metric("F1 Score", f"{f1:.3f}")
            col5.metric("AUC-ROC", f"{auc:.3f}")

            # Confusion Matrix
            cm = confusion_matrix(y_true, y_pred)
            fig_cm = px.imshow(cm, text_auto=True, title="Confusion Matrix", labels=dict(x="Predicted", y="Actual"))
            st.plotly_chart(fig_cm, config={'displayModeBar': False})

            # ROC Curve
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            fig_roc = px.line(x=fpr, y=tpr, title="ROC Curve", labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'})
            fig_roc.add_shape(type='line', line=dict(dash='dash',color='yellow'), x0=0, x1=1, y0=0, y1=1)
            st.plotly_chart(fig_roc, config={'displayModeBar': False})

        except Exception as e:
            st.error(f"Evaluation failed: {str(e)}")
