import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Paths (no config.py needed, hardcode for simplicity)
FULL_DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'smoke_detection_iot.csv')
AI_MODULE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ai_module')
SVM_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'smoke_svm_model.joblib')
SCALER_PATH = os.path.join(AI_MODULE_PATH, 'scaler.joblib')
ANOMALY_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'anomaly_model.joblib')

def train_model():
    try:
        # Load full dataset
        df = pd.read_csv(FULL_DATASET_PATH, low_memory=False)
        if 'Unnamed: 0' in df.columns:
            df.drop('Unnamed: 0', axis=1, inplace=True)
        logging.info(f"Loaded full dataset with {len(df)} rows.")

        # Outlier handling
        df['Temperature[C]'] = df['Temperature[C]'].clip(-20, 60)
        df['Humidity[%]'] = df['Humidity[%]'].clip(0, 100)
        df['TVOC[ppb]'] = df['TVOC[ppb]'].clip(0, 60000)
        df['eCO2[ppm]'] = df['eCO2[ppm]'].clip(400, 50000)
        df['PM2.5'] = df['PM2.5'].clip(0, 500)

        # Features and target
        features = ['UTC', 'Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]', 'Raw H2', 'Raw Ethanol',
                    'Pressure[hPa]', 'PM1.0', 'PM2.5', 'NC0.5', 'NC1.0', 'NC2.5', 'CNT']
        X = df[features]
        y = df['Fire Alarm']

        # Anomaly detection
        anomaly_model = IsolationForest(contamination=0.01, random_state=42)
        anomaly_model.fit(X)
        anomalies = anomaly_model.predict(X) == -1
        X_clean = X[~anomalies]
        y_clean = y[~anomalies]

        # Split and balance
        X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

        # Scale and train
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_resampled)
        X_test_scaled = scaler.transform(X_test)
        model = SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
        model.fit(X_train_scaled, y_train_resampled)

        # Evaluate
        y_pred = model.predict(X_test_scaled)
        logging.info(classification_report(y_test, y_pred))
        logging.info(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')

        # Save
        os.makedirs(AI_MODULE_PATH, exist_ok=True)
        joblib.dump(model, SVM_MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        joblib.dump(anomaly_model, ANOMALY_MODEL_PATH)
        logging.info("Models saved in ai_module/")

    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise

if __name__ == '__main__':
    train_model()