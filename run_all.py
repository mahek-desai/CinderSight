import os
import sys
import time
import signal
import subprocess
import webbrowser
from typing import Optional

try:
    import requests
except Exception:
    requests = None


ROOT = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable  # Use current interpreter/venv

BACKEND_CMD = [PYTHON, os.path.join(ROOT, "cloud_backend", "app.py")]
FRONTEND_CMD = [PYTHON, "-m", "streamlit", "run", os.path.join(ROOT, "dashboard", "app.py")]
EDGE_CMD = [PYTHON, os.path.join(ROOT, "edge_device", "simulated_edge_device.py")]

BACKEND_HEALTH_URL = "http://localhost:5000/api/sensor"
FRONTEND_URL = "http://localhost:8501"


def _print(msg: str):
    print(f"[runner] {msg}")


def is_up(url: str, timeout: float = 1.0) -> bool:
    if requests is None:
        return False
    try:
        r = requests.get(url, timeout=timeout)
        return r.status_code < 500
    except Exception:
        return False


def start_process(cmd: list, name: str) -> subprocess.Popen:
    _print(f"Starting {name}: {' '.join(cmd)}")
    # Inherit stdio so logs appear in this terminal
    return subprocess.Popen(cmd, cwd=ROOT)


def wait_until(predicate, timeout: float, step: float = 0.5) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if predicate():
            return True
        time.sleep(step)
    return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run backend, dashboard, and edge simulator together")
    parser.add_argument("--skip-edge", action="store_true", help="Do not start the edge simulator")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your browser once ready")
    parser.add_argument("--only", choices=["backend", "frontend", "edge"], help="Start only a single component")
    args = parser.parse_args()

    procs: dict[str, Optional[subprocess.Popen]] = {"backend": None, "frontend": None, "edge": None}

    try:
        # Backend
        if args.only in (None, "backend"):
            if is_up(BACKEND_HEALTH_URL):
                _print("Backend already running on http://localhost:5000")
            else:
                procs["backend"] = start_process(BACKEND_CMD, "backend")
                ok = wait_until(lambda: is_up(BACKEND_HEALTH_URL), timeout=20)
                _print("Backend is ready" if ok else "Backend not reachable yet (continuing)...")

        # Frontend (Streamlit)
        if args.only in (None, "frontend"):
            # Streamlit has no stable health endpoint; try port check by opening page later
            procs["frontend"] = start_process(FRONTEND_CMD, "dashboard")
            # Give Streamlit a moment to boot
            time.sleep(3)
            if args.open:
                try:
                    webbrowser.open_new_tab(FRONTEND_URL)
                except Exception:
                    pass
            _print(f"Dashboard starting at {FRONTEND_URL}")

        # Edge simulator
        if not args.skip_edge and args.only in (None, "edge"):
            # Small delay so backend is likely up
            if not is_up(BACKEND_HEALTH_URL):
                _print("Waiting for backend before starting edge simulator...")
                wait_until(lambda: is_up(BACKEND_HEALTH_URL), timeout=15)
            procs["edge"] = start_process(EDGE_CMD, "edge simulator")

        _print("All requested services started. Press Ctrl+C to stop.")

        # Wait here while children run
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        _print("Stopping services...")
    finally:
        # Graceful shutdown
        for name, proc in procs.items():
            if proc and proc.poll() is None:
                _print(f"Terminating {name}...")
                try:
                    proc.terminate()
                except Exception:
                    pass
        # Give time to exit
        time.sleep(2)
        for name, proc in procs.items():
            if proc and proc.poll() is None:
                _print(f"Killing {name}...")
                try:
                    proc.kill()
                except Exception:
                    pass
        _print("Done.")


if __name__ == "__main__":
    main()
