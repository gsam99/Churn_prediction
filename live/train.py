"""Train the live churn model: python train.py <folder with client_data.csv and price_data.csv>

One row per customer, so nobody appears in both the training and the test set.
The test set is used once, after the model and the threshold have been chosen.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SNAPSHOT = pd.Timestamp("2016-01-01")  # the price history ends in December 2015
CONTACT_SHARE = 0.20                   # flag the riskiest fifth of customers
NUMERIC = ["years_customer", "months_to_renewal", "yearly_kwh", "last_month_kwh",
           "net_margin", "power_margin", "max_power_kw", "products", "price_change_pct"]
CATEGORICAL = ["channel", "gas"]
CHANNELS = {"foosdfpfkusacimwkcsosbicdxkicaua": "A", "usilxuppasemubllopkaafesmlibmsdf": "B",
            "lmkebamcaaclubfxadlmueccxoimlema": "C"}


def build_features(clients, prices):
    prices = prices.sort_values("price_date").groupby("id")["price_off_peak_var"].agg(["first", "last"])
    change = ((prices["last"] / prices["first"].where(prices["first"] > 0)) - 1) * 100
    end, start = pd.to_datetime(clients["date_end"]), pd.to_datetime(clients["date_activ"])
    return pd.DataFrame({
        "years_customer": (SNAPSHOT - start).dt.days / 365.25,
        "months_to_renewal": (end - SNAPSHOT).dt.days / 30.44,
        "yearly_kwh": clients["cons_12m"].clip(lower=0),
        "last_month_kwh": clients["cons_last_month"].clip(lower=0),
        "net_margin": clients["net_margin"],
        "power_margin": clients["margin_net_pow_ele"],
        "max_power_kw": clients["pow_max"],
        "products": clients["nb_prod_act"],
        "price_change_pct": clients["id"].map(change).fillna(0).clip(-50, 50),
        "channel": clients["channel_sales"].map(CHANNELS).fillna("Other"),
        "gas": clients["has_gas"].map({"t": "yes", "f": "no"}),
    })


def candidates():
    one_hot = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    logs = ["yearly_kwh", "last_month_kwh", "net_margin", "max_power_kw"]
    rest = [c for c in NUMERIC if c not in logs]
    squash = FunctionTransformer(signed_log)
    return {
        "logistic regression": make_pipeline(
            ColumnTransformer([("log", make_pipeline(squash, StandardScaler()), logs),
                               ("num", StandardScaler(), rest), ("cat", one_hot(), CATEGORICAL)]),
            LogisticRegression(max_iter=1000)),
        "random forest": make_pipeline(
            ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", one_hot(), CATEGORICAL)]),
            RandomForestClassifier(300, min_samples_leaf=5, n_jobs=4, random_state=42)),
        "gradient boosting": make_pipeline(
            ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", one_hot(), CATEGORICAL)]),
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=12,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=42)),
    }


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main(folder):
    clients = pd.read_csv(Path(folder) / "client_data.csv")
    assert clients["id"].is_unique
    X, y = build_features(clients, pd.read_csv(Path(folder) / "price_data.csv")), clients["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores, out_of_fold = {}, {}
    for name, model in candidates().items():
        p = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        out_of_fold[name] = p
        scores[name] = {"pr_auc": round(average_precision_score(y_train, p), 3),
                        "roc_auc": round(roc_auc_score(y_train, p), 3)}
        print(f"{name:20} {scores[name]}")
    best = max(scores, key=lambda n: scores[n]["pr_auc"])
    threshold = float(np.quantile(out_of_fold[best], 1 - CONTACT_SHARE))

    model = candidates()[best].fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    flagged = p >= threshold
    metrics = {
        "model": best, "threshold": round(threshold, 4), "customers": len(X), "test_customers": len(X_test),
        "test_churners": int(y_test.sum()), "caught": int((flagged & (y_test == 1)).sum()),
        "flagged": int(flagged.sum()), "recall": round(recall_score(y_test, flagged), 3),
        "precision": round(precision_score(y_test, flagged), 3), "base_rate": round(float(y.mean()), 3),
        "pr_auc": round(average_precision_score(y_test, p), 3), "roc_auc": round(roc_auc_score(y_test, p), 3),
        "brier": round(brier_score_loss(y_test, p), 4), "cross_validation": scores,
        "typical": {**{c: round(float(X_train[c].median()), 1) for c in NUMERIC},
                    **{c: X_train[c].mode()[0] for c in CATEGORICAL}},
    }
    metrics["typical"]["products"] = int(metrics["typical"]["products"])
    joblib.dump(model, "model.joblib", compress=3)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    order = np.argsort(p); print("calibration (predicted vs actual, by fifth):",
        [(round(p[i].mean(), 3), round(y_test.values[i].mean(), 3)) for i in np.array_split(order, 5)])
    print(X.describe(percentiles=[.05, .5, .95]).round(1).to_string())


if __name__ == "__main__":
    # Import by name so the saved model can be loaded by the API.
    import train
    train.main(sys.argv[1])
