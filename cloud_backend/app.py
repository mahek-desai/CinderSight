from flask import Flask, request, jsonify
import sqlite3
from datetime import datetime
import os
import joblib
import numpy as np
import logging
from sklearn.ensemble import IsolationForest
import pandas as pd

app = Flask(__name__)

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_PATH = os.path.join(os.path.dirname(__file__), 'sensor_data.db')

# Load models
AI_MODULE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ai_module')
RF_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'smoke_rf_model.joblib')
SCALER_PATH = os.path.join(AI_MODULE_PATH, 'scaler.joblib')
ANOMALY_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'anomaly_model.joblib')

rf_model = None
scaler = None
anomaly_model = None
if os.path.exists(RF_MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(ANOMALY_MODEL_PATH):
    rf_model = joblib.load(RF_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
    logging.info("Models loaded successfully.")
else:
    logging.warning("Models not found. Inference disabled.")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DROP TABLE IF EXISTS sensor_data")
    logging.info("Creating sensor_data table.")
    c.execute('''CREATE TABLE sensor_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        UTC INTEGER,
        temperature REAL,
        humidity REAL,
        tvoc REAL,
        co2 REAL,
        h2 REAL,
        ethanol REAL,
        pressure REAL,
        pm1 REAL,
        pm25 REAL,
        nc05 REAL,
        nc10 REAL,
        nc25 REAL,
        cnt REAL,
        fire_alarm INTEGER,
        prediction INTEGER,
        probability REAL,
        anomaly INTEGER
    )''')
    conn.commit()
    conn.close()

@app.route('/api/sensor', methods=['POST'])
def receive_sensor_data():
    try:
        data = request.json
        required = [
            'timestamp', 'UTC', 'Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]',
            'Raw H2', 'Raw Ethanol', 'Pressure[hPa]', 'PM1.0', 'PM2.5', 'NC0.5', 'NC1.0', 'NC2.5', 'CNT', 'Fire Alarm'
        ]
        # Case-insensitive, preserve valid falsy values (e.g., 0)
        normalized = {}
        for k in required:
            if k in data:
                normalized[k] = data[k]
            elif k.lower() in data:
                normalized[k] = data[k.lower()]
            else:
                normalized[k] = None
        data = normalized
        if not all(v is not None for v in data.values()):
            return jsonify({'error': 'Missing fields'}), 400

        # Inference
        prediction = None
        probability = None
        anomaly = None
        if rf_model and scaler and anomaly_model:
            features = np.array([float(data[k]) for k in required[2:14]]).reshape(1, -1)
            scaled = scaler.transform(features)
            prediction = int(rf_model.predict(scaled)[0])
            probability = float(rf_model.predict_proba(scaled)[0][1])
            anomaly = int(anomaly_model.predict(scaled)[0])

        # Store
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''INSERT INTO sensor_data (
            timestamp, UTC, temperature, humidity, tvoc, co2, h2, ethanol, pressure, pm1, pm25, nc05, nc10, nc25, cnt, fire_alarm, prediction, probability, anomaly
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (
                data['timestamp'], data['UTC'], data['Temperature[C]'], data['Humidity[%]'], data['TVOC[ppb]'],
                data['eCO2[ppm]'], data['Raw H2'], data['Raw Ethanol'], data['Pressure[hPa]'], data['PM1.0'],
                data['PM2.5'], data['NC0.5'], data['NC1.0'], data['NC2.5'], data['CNT'], data['Fire Alarm'],
                prediction, probability, anomaly
            )
        )
        conn.commit()
        conn.close()
        logging.info(f"Stored data: timestamp={data['timestamp']}, prediction={prediction}")

        return jsonify({'status': 'success', 'prediction': prediction, 'probability': probability, 'anomaly': anomaly, 'fire_alarm': data['Fire Alarm']})

    except Exception as e:
        logging.error(f"Error in receive_sensor_data: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/sensor', methods=['GET'])
def get_sensor_data():
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query('SELECT * FROM sensor_data ORDER BY id DESC', conn)
        conn.close()
        return jsonify(df.to_dict(orient='records'))
    except Exception as e:
        logging.error(f"Error in get_sensor_data: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/simulate', methods=['POST'])
def simulate_prediction():
    try:
        data = request.json
        required = [
            'UTC', 'Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]',
            'Raw H2', 'Raw Ethanol', 'Pressure[hPa]', 'PM1.0', 'PM2.5', 'NC0.5', 'NC1.0', 'NC2.5', 'CNT'
        ]
        # Case-insensitive, preserve valid falsy values (e.g., 0)
        normalized = {}
        for k in required:
            if k in data:
                normalized[k] = data[k]
            elif k.lower() in data:
                normalized[k] = data[k.lower()]
            else:
                normalized[k] = None
        data = normalized
        if not all(v is not None for v in data.values()):
            return jsonify({'error': 'Missing fields'}), 400

        # Inference
        prediction = None
        probability = None
        anomaly = None
        if rf_model and scaler and anomaly_model:
            features = np.array([float(data[k]) for k in required[1:13]]).reshape(1, -1)
            scaled = scaler.transform(features)
            prediction = int(rf_model.predict(scaled)[0])
            probability = float(rf_model.predict_proba(scaled)[0][1])
            anomaly = int(anomaly_model.predict(scaled)[0])

        logging.info(f"Simulation: prediction={prediction}, probability={probability}")

        return jsonify({'prediction': prediction, 'probability': probability, 'anomaly': anomaly})

    except Exception as e:
        logging.error(f"Error in simulate_prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/retrain', methods=['POST'])
def retrain():
    try:
        from ai_module.train_model import train_model
        train_model()
        global rf_model, scaler, anomaly_model
        rf_model = joblib.load(RF_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
        logging.info("Model retrained successfully.")
        return jsonify({'status': 'retrained'})
    except Exception as e:
        logging.error(f"Retraining failed: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)