import os
import sys
from functools import lru_cache

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from data_load.pre_processing import data_pre_processing, learn_categories
from Script.pipeline_building import split_customers

NO_CATEGORIES = {"channel_sales": [], "origin_up": []}


@lru_cache
def read_raw():
    return (
        pd.read_csv(os.path.join(ROOT, "Data", "client_data.csv")),
        pd.read_csv(os.path.join(ROOT, "Data", "price_data.csv")),
    )


def load_raw():
    # pre-processing edits its inputs, so hand out copies
    return tuple(df.copy() for df in read_raw())


@pytest.fixture(scope="module")
def features():
    clients, prices = load_raw()
    return data_pre_processing(clients, prices, learn_categories(clients))


def test_one_row_per_customer(features):
    clients, _ = load_raw()
    assert features["id"].is_unique
    assert set(features["id"]) == set(clients["id"])


def test_no_customer_in_both_sets(features):
    train, test = split_customers(features, 0.2)
    assert set(train["id"]).isdisjoint(test["id"])
    assert len(train) + len(test) == len(features)
    assert train["churn"].mean() == pytest.approx(test["churn"].mean(), abs=0.001)


def test_split_rejects_repeated_customers(features):
    with pytest.raises(ValueError):
        split_customers(pd.concat([features, features.head(5)]), 0.2)


def one_customer(has_gas):
    clients, prices = load_raw()
    client = clients.head(1).drop(columns="churn").assign(has_gas=has_gas)
    return client, prices[prices["id"] == client["id"].iloc[0]].head(1)


@pytest.mark.parametrize("value,expected", [("t", 1), ("f", 0), (True, 1), (False, 0)])
def test_has_gas_accepts_csv_and_api_values(value, expected):
    assert data_pre_processing(*one_customer(value), NO_CATEGORIES)["has_gas"].tolist() == [expected]


def test_has_gas_rejects_unknown_values():
    with pytest.raises(ValueError):
        data_pre_processing(*one_customer("yes"), NO_CATEGORIES)


def test_preprocessing_writes_no_files(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("pre-processing must not write files")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    data_pre_processing(*one_customer(True), NO_CATEGORIES)
