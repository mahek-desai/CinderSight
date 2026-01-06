# CinderSight

An end-to-end IoT + ML system for smoke and fire-risk detection with:
- Edge data ingestion (simulated device)
- Cloud Flask API for storage and inference
- Streamlit digital twin dashboard for monitoring and what-if simulation
- One-command runner to launch the whole stack

## Features
- Realtime ingestion of sensor metrics (temperature, humidity, TVOC, CO2, particulates, etc.)
- ML inference (Random Forest + scaler) and anomaly detection pipeline
- SQLite persistence via simple, portable schema
- Live Streamlit dashboard with trends, alerts, and what-if controls
- Unified runner to start backend, dashboard, and edge simulator together

## Repository Layout
- cloud_backend/app.py — Flask API, SQLite storage, ML inference, retraining endpoint
- dashboard/app.py — Streamlit dashboard (live feed, what-if, evaluation)
- edge_device/simulated_edge_device.py — CSV-driven edge simulator
- ai_module/ — Models (.joblib) and dataset (smoke_edited.csv)
- run_all.py — One-command startup for all components
- requirements.txt — Project dependencies

## Quick Start
Prerequisites: Python 3.10+ (project tested with 3.13 venv), pip, git.

1) Create and activate a virtual environment (recommended)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Run everything (backend + dashboard + edge simulator)
```powershell
python run_all.py --open
```
- Backend: http://localhost:5000
- Dashboard: http://localhost:8501

Common variants:
```powershell
python run_all.py --skip-edge --open   # start without the edge simulator
python run_all.py --only backend       # start just the Flask API
python run_all.py --only frontend      # start just the Streamlit app
python run_all.py --only edge          # start just the edge simulator
```

## VS Code Tasks
Tasks are preconfigured in .vscode/tasks.json:
- run: all — starts backend, frontend, and simulator in parallel
- backend: flask — Flask API only
- frontend: streamlit — Streamlit dashboard only
- edge: simulator — Edge data sender (CSV-driven)

Use: Terminal → Run Task → select a task.

## API Endpoints (Flask)
- POST /api/sensor — Ingest sensor reading; returns prediction, probability, anomaly
- GET /api/sensor — Fetch recent rows as JSON
- POST /api/simulate — Simulate a prediction from manual inputs (dashboard tab)
- POST /api/retrain — Retrain ML model (loads into memory upon success)

SQLite DB file: cloud_backend/sensor_data.db (created at runtime)

## Models
- ai_module/smoke_rf_model.joblib — RandomForestClassifier
- ai_module/scaler.joblib — Feature scaler for the same feature order used in training
- ai_module/anomaly_model.joblib — IsolationForest for anomaly detection

Data features expected by API:
- Temperature[C], Humidity[%], TVOC[ppb], eCO2[ppm], Raw H2, Raw Ethanol,
  Pressure[hPa], PM1.0, PM2.5, NC0.5, NC1.0, NC2.5, CNT, Fire Alarm

## Troubleshooting
- Port in use: Stop existing servers, then run `python run_all.py --open` again.
- Missing fields (400): Ensure all required keys are present; backend parsing accepts zeros correctly.
- Dashboard blank: Wait a few seconds after startup or press the "Reset Data Feed" button.

## Contributing
- Open issues and PRs are welcome.
- Keep changes focused, with clear descriptions and testing steps.

## License
Add your preferred license file if you intend to open-source this project.
