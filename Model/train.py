import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, recall_score, precision_score

# Best trial of the last `pipeline_building.py --tune` run
DEFAULT_PARAMS = {
    "n_estimators": 391,
    "max_depth": 26,
    "min_samples_split": 8,
    "min_samples_leaf": 4,
    "max_features": None,
    "class_weight": None,
    "bootstrap": True,
}

def train_model(x_train, x_test, y_train, y_test, threshold=0.5, params=None):
    params = params or {**DEFAULT_PARAMS, "random_state": 42, "n_jobs": -1}
    model = RandomForestClassifier(**params)

    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    mlflow.log_metric("recall", recall_score(y_test, preds))
    mlflow.log_metric("precision", precision_score(y_test, preds))
    mlflow.log_metric("pr_auc", average_precision_score(y_test, proba))

    return model