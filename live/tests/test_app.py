import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1]))
import app as service
import train

client = TestClient(service.app)
TYPICAL = service.TYPICAL


def predict(**changes):
    return client.post("/api/predict", json={**TYPICAL, **changes})


def test_pages_load():
    assert "Will this customer leave" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/model").json()["test_customers"] > 0


def test_typical_customer_has_no_effects():
    r = predict()
    assert r.status_code == 200 and r.json()["effects"] == []


@pytest.mark.parametrize("change", [{"max_power_kw": 60}, {"channel": "C"}, {"power_margin": 80},
                                    {"years_customer": 2.5}, {"yearly_kwh": 500000}, {"months_to_renewal": 1}])
def test_inputs_reach_the_model(change):
    assert predict(**change).json()["probability"] != predict().json()["probability"]


def test_flag_matches_threshold():
    for margin in (0, 30, 80, 120):
        r = predict(power_margin=margin).json()
        assert 0 <= r["probability"] <= 1
        assert r["flagged"] == (r["probability"] >= r["threshold"]) or abs(r["probability"] - r["threshold"]) < 1e-3


@pytest.mark.parametrize("bad", [{"years_customer": -1}, {"channel": "Z"}, {"products": 0}, {"extra": 1}])
def test_bad_input_is_rejected(bad):
    assert predict(**bad).status_code == 422


def test_one_row_per_customer():
    clients = pd.DataFrame({"id": ["a", "b"], "date_end": ["2016-06-01"] * 2, "date_activ": ["2012-06-01"] * 2,
        "cons_12m": [1, 2], "cons_last_month": [1, 2], "net_margin": [1, 2], "margin_net_pow_ele": [1, 2],
        "pow_max": [1, 2], "nb_prod_act": [1, 1], "channel_sales": ["MISSING"] * 2, "has_gas": ["t", "f"]})
    prices = pd.DataFrame({"id": ["a"] * 12 + ["b"] * 12, "price_date": [f"2015-{m:02}-01" for m in range(1, 13)] * 2,
                           "price_off_peak_var": [0.1] * 11 + [0.11] + [0.1] * 12})
    X = train.build_features(clients, prices)
    assert len(X) == 2 and list(X["gas"]) == ["yes", "no"]
    assert X["price_change_pct"].round(1).tolist() == [10.0, 0.0]
