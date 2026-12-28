"""The API must score a customer exactly as the training pipeline would."""
import json
import os
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from data_load.pre_processing import data_pre_processing
from src.app import main

api = TestClient(main.app)
N = 40


@pytest.fixture(scope="module")
def raw():
    clients = pd.read_csv(os.path.join(ROOT, "Data", "client_data.csv")).sample(N, random_state=0)
    prices = pd.read_csv(os.path.join(ROOT, "Data", "price_data.csv"))
    return clients, prices[prices["id"].isin(clients["id"])]


@pytest.fixture(scope="module")
def payloads(raw):
    clients, prices = raw
    result = {}
    for client in json.loads(clients.drop(columns="churn").to_json(orient="records", double_precision=15)):
        client["has_gas"] = client["has_gas"] == "t"
        history = prices[prices["id"] == client["id"]]
        result[client["id"]] = {
            "client": client,
            "price": json.loads(history.to_json(orient="records", double_precision=15)),
        }
    return result


def test_api_matches_training_features_and_model(raw, payloads):
    table = data_pre_processing(*raw, main.preprocessing["categories"]).set_index("id")
    expected = main.model.predict_proba(table[main.preprocessing["feature_columns"]])[:, 1]
    for customer_id, probability in zip(table.index, expected):
        body = api.post("/predict", json=payloads[customer_id]).json()
        assert body["probability"] == pytest.approx(probability, abs=1e-9)
        assert body["threshold"] == main.preprocessing["threshold"]
        assert body["prediction"] == int(body["probability"] >= body["threshold"])


def build(payload):
    client = main.ClientData(**payload["client"])
    prices = [main.PriceData(**p) for p in payload["price"]]
    change = payload.get("price_change")
    return main.build_features(client, prices, main.PriceChange(**change) if change else None).iloc[0]


def test_inputs_reach_the_model(payloads):
    payload = next(iter(payloads.values()))
    channel = main.preprocessing["categories"]["channel_sales"][0]
    origin = main.preprocessing["categories"]["origin_up"][0]
    client = {**payload["client"], "has_gas": True, "channel_sales": channel, "origin_up": origin,
              "date_activ": "2010-01-01", "date_end": "2016-06-01"}
    change = {"off_peak_var_jan_dec": 0.5, "off_peak_fix_jan_dec": 2.0}
    row = build({"client": client, "price": payload["price"][:1], "price_change": change})
    assert row["has_gas"] == 1
    assert row[channel] == 1
    assert row[f"origin_up_{origin}"] == 1
    assert row["Tenure"] == 6
    assert row["off_peak_var_jan_dec"] == 0.5
    assert row["off_peak_fix_jan_dec"] == 2.0


def test_single_month_object_is_accepted(payloads):
    payload = next(iter(payloads.values()))
    assert api.post("/predict", json={**payload, "price": payload["price"][0]}).status_code == 200


def test_bad_prices_are_rejected(payloads):
    first, second = list(payloads.values())[:2]
    assert api.post("/predict", json={**first, "price": []}).status_code == 422
    assert api.post("/predict", json={**first, "price": second["price"]}).status_code == 422


def test_ui_sends_what_the_user_typed(monkeypatch, payloads):
    from src.app import UI

    sent = {}

    def post(url, json, timeout):
        sent.update(json)
        return api.post("/predict", json=json)

    monkeypatch.setattr(UI.requests, "post", post)
    payload = next(iter(payloads.values()))
    price = payload["price"][0]
    message = UI.predict(**{**payload["client"], "has_gas": True},
                         **{k: v for k, v in price.items() if k.startswith("price_") and k != "price_date"},
                         off_peak_var_jan_dec=0.01, off_peak_fix_jan_dec=1.5)
    assert "churn probability" in message
    assert sent["client"] == {**payload["client"], "has_gas": True}
    assert sent["price_change"] == {"off_peak_var_jan_dec": 0.01, "off_peak_fix_jan_dec": 1.5}


def test_ui_explains_bad_input(monkeypatch, payloads):
    from src.app import UI

    monkeypatch.setattr(UI.requests, "post", lambda url, json, timeout: api.post("/predict", json=json))
    payload = next(iter(payloads.values()))
    price = {k: v for k, v in payload["price"][0].items() if k not in ("id", "price_date")}
    message = UI.predict(**{**payload["client"], "date_end": "soon"}, **price,
                         off_peak_var_jan_dec=0, off_peak_fix_jan_dec=0)
    assert "date_end" in message
