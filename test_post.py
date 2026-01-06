import requests
import json
from datetime import datetime, timezone
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Sample data (enhanced with current timestamp for realism)
data = {
    'timestamp': datetime.now(timezone.utc).isoformat(),
    'UTC': int(datetime.now(timezone.utc).timestamp()),
    'Temperature[C]': 25.0,
    'Humidity[%]': 50.0,
    'TVOC[ppb]': 1.0,
    'eCO2[ppm]': 500.0,
    'Raw H2': 1.0,
    'Raw Ethanol': 2.0,
    'Pressure[hPa]': 1013.0,
    'PM1.0': 10.0,
    'PM2.5': 20.0,
    'NC0.5': 5.0,
    'NC1.0': 3.0,
    'NC2.5': 1.0,
    'CNT': 100.0,
    'Fire Alarm': 1
}

url = "http://localhost:5000/api/sensor"

logging.info(f"Sending POST request to {url}")
logging.info(f"Data: {json.dumps(data, indent=2)}")

try:
    response = requests.post(url, json=data, timeout=5)
    logging.info(f"Status Code: {response.status_code}")
    logging.info(f"Response: {response.text}")
except Exception as e:
    logging.error(f"Error: {e}")