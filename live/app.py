"""Live churn predictor: serves the page at / and predictions at /api/predict."""
import json
import os
from pathlib import Path
from typing import Literal

# One prediction is tiny: a thread per core only adds waiting, most of all on a small server.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).parent
model = joblib.load(HERE / "model.joblib")
metrics = json.loads((HERE / "metrics.json").read_text())
TYPICAL = metrics["typical"]
app = FastAPI(title="Churn Prediction", version="2.0.0",
              description="Estimates how likely an energy customer is to leave.")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    years_customer: float = Field(ge=0, le=20)
    months_to_renewal: float = Field(ge=0, le=24)
    yearly_kwh: float = Field(ge=0, le=10_000_000)
    last_month_kwh: float = Field(ge=0, le=1_000_000)
    net_margin: float = Field(ge=0, le=30_000)
    power_margin: float = Field(ge=0, le=500)
    max_power_kw: float = Field(ge=1, le=500)
    products: int = Field(default=TYPICAL["products"], ge=1, le=10)  # little effect
    price_change_pct: float = Field(ge=-50, le=50)
    channel: Literal["A", "B", "C", "Other"]
    gas: Literal["yes", "no"] = TYPICAL["gas"]  # little effect


@app.post("/api/predict")
def predict(customer: Customer):
    row = customer.model_dump()
    # Row 0 is the customer; each other row resets one detail to a typical value.
    rows = pd.DataFrame([row] + [{**row, k: v} for k, v in TYPICAL.items()])
    p = model.predict_proba(rows)[:, 1]
    effects = [{"feature": k, "points": round(float(p[0] - q) * 100, 1)} for k, q in zip(TYPICAL, p[1:])]
    effects = sorted((e for e in effects if abs(e["points"]) >= 0.1), key=lambda e: -abs(e["points"]))
    return {"probability": round(float(p[0]), 4), "flagged": bool(p[0] >= metrics["threshold"]),
            "threshold": metrics["threshold"], "effects": effects}


@app.get("/api/model")
def about():
    return metrics


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
