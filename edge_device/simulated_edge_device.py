import random
import time
from datetime import datetime, timezone
import requests
import csv
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SimulatedSensor:
    def __init__(self, name, min_val, max_val, noise=0.05):
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.noise = noise

    def read(self, fire_mode=False):
        if fire_mode:
            base = random.uniform(self.max_val * 0.7, self.max_val) if self.name in ['Temperature[C]', 'eCO2[ppm]', 'PM2.5', 'TVOC[ppb]'] else random.uniform(self.min_val, self.max_val * 0.3)
        else:
            base = random.uniform(self.min_val, self.max_val)
        noise = random.uniform(-self.noise, self.noise) * (self.max_val - self.min_val)
        return round(base + noise, 2)

class EdgeDevice:
    def __init__(self):
        self.sensors = {
            'Temperature[C]': SimulatedSensor('Temperature[C]', 20, 40),
            'Humidity[%]': SimulatedSensor('Humidity[%]', 30, 80),
            'TVOC[ppb]': SimulatedSensor('TVOC[ppb]', 0, 1000),
            'eCO2[ppm]': SimulatedSensor('eCO2[ppm]', 400, 2000),
            'Raw H2': SimulatedSensor('Raw H2', 0, 50000),
            'Raw Ethanol': SimulatedSensor('Raw Ethanol', 0, 50000),
            'Pressure[hPa]': SimulatedSensor('Pressure[hPa]', 900, 1100),
            'PM1.0': SimulatedSensor('PM1.0', 0, 100),
            'PM2.5': SimulatedSensor('PM2.5', 0, 150),
            'NC0.5': SimulatedSensor('NC0.5', 0, 10000),
            'NC1.0': SimulatedSensor('NC1.0', 0, 5000),
            'NC2.5': SimulatedSensor('NC2.5', 0, 1000),
            'CNT': SimulatedSensor('CNT', 0, 1000)
        }

    def collect_data(self, fire_mode=False):
        data = {name: sensor.read(fire_mode) for name, sensor in self.sensors.items()}
        data['timestamp'] = datetime.now(timezone.utc).isoformat()
        data['UTC'] = int(datetime.now(timezone.utc).timestamp())
        data['Fire Alarm'] = 1 if fire_mode else 0
        return data

    def send_to_cloud(self, data, url="http://localhost:5000/api/sensor"):
        try:
            response = requests.post(url, json=data, timeout=3)
            if response.status_code == 200:
                logging.info(f"SENT: {data}")
                return response.json()
            else:
                logging.error(f"Send failed: {response.text}, status: {response.status_code}")
        except Exception as e:
            logging.error(f"Exception: {e}")

    def run(self, interval=2, fire_probability=0.1):
        while True:
            fire_mode = random.random() < fire_probability
            data = self.collect_data(fire_mode)
            self.send_to_cloud(data)
            time.sleep(interval)

class EdgeDeviceCSV:
    def __init__(self, csv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ai_module', 'smoke_edited.csv')):
        self.csv_path = csv_path

    def send_to_cloud(self, data, url="http://localhost:5000/api/sensor"):
        try:
            response = requests.post(url, json=data, timeout=3)
            if response.status_code == 200:
                resp_json = response.json()
                logging.info(f"SENT: {data} -> Prediction: {resp_json.get('prediction')}, Prob: {resp_json.get('probability', 0):.3f}, Fire Alarm: {data['Fire Alarm']}")
                return resp_json
            else:
                logging.error(f"Send failed: {response.text}, status: {response.status_code}")
        except Exception as e:
            logging.error(f"Exception: {e}")

    def run(self, interval=2):
        try:
            with open(self.csv_path, 'r') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    data = {
                        'timestamp': datetime.fromtimestamp(float(row['UTC']), timezone.utc).isoformat(),
                        'UTC': float(row['UTC']),
                        'Temperature[C]': float(row['Temperature[C]']),
                        'Humidity[%]': float(row['Humidity[%]']),
                        'TVOC[ppb]': float(row['TVOC[ppb]']),
                        'eCO2[ppm]': float(row['eCO2[ppm]']),
                        'Raw H2': float(row['Raw H2']),
                        'Raw Ethanol': float(row['Raw Ethanol']),
                        'Pressure[hPa]': float(row['Pressure[hPa]']),
                        'PM1.0': float(row['PM1.0']),
                        'PM2.5': float(row['PM2.5']),
                        'NC0.5': float(row['NC0.5']),
                        'NC1.0': float(row['NC1.0']),
                        'NC2.5': float(row['NC2.5']),
                        'CNT': float(row['CNT']),
                        'Fire Alarm': int(row['Fire Alarm'])
                    }
                    self.send_to_cloud(data)
                    time.sleep(interval)
        except Exception as e:
            logging.error(f"CSV run error: {e}")

if __name__ == "__main__":
    edge_csv = EdgeDeviceCSV()
    edge_csv.run(interval=2)