import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "artifacts" / "fouling_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
FEATURES = [
    "Operating_Hours", "Hot_Inlet_Temp", "Hot_Outlet_Temp",
    "Cold_Inlet_Temp", "Cold_Outlet_Temp", "Mass_Flow_Rate",
    "Pressure_Drop_kPa"
]

_model = None
_metrics = None

def load_assets():
    global _model, _metrics
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _metrics is None:
        _metrics = json.loads(METRICS_PATH.read_text())
    return _model, _metrics

class handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_GET(self):
        try:
            _, metrics = load_assets()
            self._send(200, {"status": "ok", "features": FEATURES, "metrics": metrics})
        except Exception as exc:
            self._send(500, {"error": "Unable to load model assets", "detail": str(exc)})

    def do_POST(self):
        try:
            model, metrics = load_assets()
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            values = payload.get("features", {})
            missing = [name for name in FEATURES if name not in values]
            if missing:
                return self._send(400, {"error": "Missing input fields", "fields": missing})
            row = []
            for name in FEATURES:
                value = float(values[name])
                if not np.isfinite(value):
                    return self._send(400, {"error": f"{name} must be a finite number"})
                row.append(value)
            prediction = float(model.predict([row])[0])
            self._send(200, {
                "prediction": prediction,
                "unit": "m²·K/W",
                "model": metrics["selected_model"],
                "interpretation": (
                    "This is a model estimate from the supplied dataset, not a direct sensor measurement "
                    "or an automatic maintenance decision."
                )
            })
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": f"Invalid request: {exc}"})
        except Exception as exc:
            self._send(500, {"error": "Prediction failed", "detail": str(exc)})
