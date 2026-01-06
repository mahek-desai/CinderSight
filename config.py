import os

# Dataset paths (adjusted to match your structure)
FULL_DATASET_PATH = os.getenv('FULL_DATASET_PATH', 'smoke_detection_iot.csv')
EDITED_DATASET_PATH = os.getenv('EDITED_DATASET_PATH', 'ai_module/smoke_edited.csv')

# Backend
API_HOST = os.getenv('API_HOST', 'localhost')
API_PORT = int(os.getenv('API_PORT', 5000))
API_URL = f"http://{API_HOST}:{API_PORT}/api/sensor"
DB_PATH = os.getenv('DB_PATH', 'sensor_data.db')

# Model paths (adjusted to match ai_module/)
AI_MODULE_PATH = os.getenv('AI_MODULE_PATH', 'ai_module')
SVM_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'smoke_svm_model.joblib')
SCALER_PATH = os.path.join(AI_MODULE_PATH, 'scaler.joblib')
ANOMALY_MODEL_PATH = os.path.join(AI_MODULE_PATH, 'anomaly_model.joblib')

# Dashboard refresh interval
DASHBOARD_REFRESH_INTERVAL = int(os.getenv('DASHBOARD_REFRESH_INTERVAL', 2))