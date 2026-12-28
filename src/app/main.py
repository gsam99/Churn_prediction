import os
import sys
from datetime import date

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# add project root to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)
from data_load.pre_processing import data_pre_processing

artifacts_dir = os.path.join(project_root, "artifacts")
model = joblib.load(os.path.join(artifacts_dir, "model.pkl"))
preprocessing = joblib.load(os.path.join(artifacts_dir, "preprocessing.pkl"))

app = FastAPI(title="Churn Prediction System",
              description="ML predicting customers for energy industry",
              version="1.1.0")


@app.get("/")
def root():
    return {"status": "ok"}


class ClientData(BaseModel):
    id: str
    channel_sales: str
    cons_12m: float
    cons_gas_12m: float
    cons_last_month: float
    date_activ: date
    date_end: date
    date_modif_prod: date
    date_renewal: date
    forecast_cons_12m: float
    forecast_cons_year: float
    forecast_discount_energy: float
    forecast_meter_rent_12m: float
    forecast_price_energy_off_peak: float
    forecast_price_energy_peak: float
    forecast_price_pow_off_peak: float
    has_gas: bool
    imp_cons: float
    margin_gross_pow_ele: float
    margin_net_pow_ele: float
    nb_prod_act: float
    net_margin: float
    num_years_antig: float
    origin_up: str
    pow_max: float


class PriceData(BaseModel):
    id: str
    price_date: date
    price_off_peak_var: float
    price_peak_var: float
    price_mid_peak_var: float
    price_off_peak_fix: float
    price_peak_fix: float
    price_mid_peak_fix: float


class PriceChange(BaseModel):
    """January minus December prices, for callers without a monthly history."""
    off_peak_var_jan_dec: float
    off_peak_fix_jan_dec: float


class Prediction(BaseModel):
    prediction: int
    probability: float
    threshold: float


def build_features(client, prices, price_change=None):
    client_df = pd.DataFrame([client.model_dump()])
    price_df = pd.DataFrame([p.model_dump() for p in prices])
    features = data_pre_processing(client_df, price_df, preprocessing["categories"])
    if price_change is not None:
        for name, value in price_change.model_dump().items():
            features[name] = value
    # Selecting (not reindexing) fails loudly if a trained feature is ever missing
    return features[preprocessing["feature_columns"]]


@app.post("/predict", response_model=Prediction)
def predict(client: ClientData, price: PriceData | list[PriceData], price_change: PriceChange | None = None):
    """`price` is the monthly price history (ideally January to December) or a single month.

    With a single month the January-December change is 0 unless `price_change` is given.
    """
    prices = price if isinstance(price, list) else [price]
    if not prices or any(p.id != client.id for p in prices):
        raise HTTPException(422, "price needs at least one row, all with the same id as client")
    probability = float(model.predict_proba(build_features(client, prices, price_change))[0, 1])
    threshold = preprocessing["threshold"]
    return Prediction(prediction=int(probability >= threshold), probability=probability, threshold=threshold)
