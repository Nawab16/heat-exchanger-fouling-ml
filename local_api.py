from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
FEATURES = ["Operating_Hours", "Hot_Inlet_Temp", "Hot_Outlet_Temp",
            "Cold_Inlet_Temp", "Cold_Outlet_Temp", "Mass_Flow_Rate",
            "Pressure_Drop_kPa"]
model = joblib.load(ROOT / "artifacts" / "fouling_model.joblib")
metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
app = FastAPI(title="ThermoSense Fouling Prediction API")

class PredictionInput(BaseModel):
    features: dict[str, float]

@app.get("/api")
def get_info():
    return {"status": "ok", "features": FEATURES, "metrics": metrics}

@app.post("/api")
def predict(payload: PredictionInput):
    missing = [f for f in FEATURES if f not in payload.features]
    if missing:
        raise HTTPException(status_code=400, detail={"missing_fields": missing})
    try:
        row = pd.DataFrame([[float(payload.features[f]) for f in FEATURES]], columns=FEATURES)
        prediction = float(model.predict(row)[0])
        return {"prediction": prediction, "unit": "m²·K/W",
                "model": metrics["selected_model"],
                "interpretation": "Dataset-based estimate; not a direct sensor measurement or automatic maintenance decision."}
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")

app.mount("/", StaticFiles(directory=ROOT), name="static")
