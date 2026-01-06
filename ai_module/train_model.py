import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Paths (adjusted for robustness, assume data in root/data)
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'smoke_detection_iot.csv')
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
RF_MODEL_PATH = os.path.join(MODEL_DIR, 'smoke_rf_model.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, 'anomaly_model.joblib')

def train_model():
    try:
        # Load full dataset (62.5k rows)
        df = pd.read_csv(DATA_PATH)
        logging.info(f"Loaded full dataset with {len(df)} rows.")

        # Drop unnecessary columns
        df = df.drop(columns=['Unnamed: 0', 'UTC', 'CNT'], errors='ignore')

        # Handle NaNs and outliers
        df = df.fillna(df.median(numeric_only=True))
        df = df.clip(lower=df.quantile(0.01), upper=df.quantile(0.99), axis=1)  # Clip outliers

        # Features and target
        X = df.drop('Fire Alarm', axis=1)
        y = df['Fire Alarm']

        # Check for imbalance
        logging.info(f"Class distribution: {y.value_counts(normalize=True).to_dict()}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train RandomForest (innovative: better than SVM, with feature importance)
        rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        rf_model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred = rf_model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        logging.info(f"Accuracy: {acc:.4f}")
        logging.info(classification_report(y_test, y_pred))
        logging.info(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

        # Train anomaly detection model (innovative: detect unusual readings)
        anomaly_model = IsolationForest(contamination=0.01, random_state=42)
        anomaly_model.fit(X_train_scaled)

        # Save models
        joblib.dump(rf_model, RF_MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        joblib.dump(anomaly_model, ANOMALY_MODEL_PATH)
        logging.info("Models saved successfully.")

    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == '__main__':
    train_model()