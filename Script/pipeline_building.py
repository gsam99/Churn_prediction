# create complete pipeline-> data loading -> feature building -> model building ->model evaluation
import argparse
import mlflow
import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from data_load.data_loader import load_data
from data_load.pre_processing import data_pre_processing, learn_categories
from Model.train import DEFAULT_PARAMS, train_model
from Model.tune import tune_model
from Model.evaluate import evaluate_model, suggest_threshold


def split_customers(df, test_size):
    """Stratified train/test split of the one-row-per-customer table."""
    if df["id"].duplicated().any():
        raise ValueError("Customer ids repeat: a row-level split would leak customers")
    return train_test_split(df, test_size=test_size, random_state=42, stratify=df["churn"])


def main( ):
    #---------------------Args Parser----------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--client_file", required=True)
    parser.add_argument("--price_file", required=True)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=None,
                        help="decision cut-off; default: best F1 on out-of-fold training predictions")
    parser.add_argument("--tune", action="store_true",
                        help="search hyperparameters with Optuna instead of using DEFAULT_PARAMS")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--experiment", default="Churn_prediction")
    parser.add_argument("--mlflow_uri", default=None)
    args = parser.parse_args()

    # --------------------- MLflow configuration ------------------------
    from pathlib import Path
    import json, joblib

    project_root_path = Path(__file__).resolve().parents[1]
    project_root = str(project_root_path)  # keep your existing os.path usage

    ml_run_path = args.mlflow_uri or f"sqlite:///{project_root_path.as_posix()}/mlflow.db"
    mlflow.set_tracking_uri(ml_run_path)
    mlflow.set_experiment(args.experiment)

    # --------------------- EVERYTHING inside the run -------------------
    with mlflow.start_run():
        mlflow.log_param("model", "Random Forest Classifier")
        mlflow.log_param("test_size", args.test_size)

        # ------------------- data loading ---------------------------
        data_dir = os.path.join(project_root, "Data")
        client_filename = os.path.join(data_dir, args.client_file)
        price_filename = os.path.join(data_dir, args.price_file)

        client_data = load_data(client_filename)
        price_data = load_data(price_filename)

        # ------------------- pre-processing -------------------------
        categories = learn_categories(client_data)
        df = data_pre_processing(client_data, price_data, categories)
        df.to_csv(os.path.join(data_dir, "final_data.csv"), index=False)

        # ------------------- Meta Data consistency ------------------
        artifacts_dir = os.path.join(project_root, "artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)

        # IMPORTANT: keep feature list consistent with what you actually train on
        X_features = list(df.drop(columns=["churn", "id"]).columns)

        with open(os.path.join(artifacts_dir, "X_features.json"), "w") as f:
            json.dump(X_features, f)

        mlflow.log_text("\n".join(X_features), artifact_file="X_features.txt")

        # ------------------- Train/Test Split -----------------------
        train_df, test_df = split_customers(df, args.test_size)
        x_train, y_train = train_df[X_features], train_df["churn"]
        x_test, y_test = test_df[X_features], test_df["churn"]

        # ------------------- Model Tuning ---------------------------
        best_params = tune_model(x_train, y_train, args.n_jobs) if args.tune else DEFAULT_PARAMS

        params = {**best_params, "n_jobs": args.n_jobs, "random_state": 42}
        for k, v in params.items():
            mlflow.log_param(k, v)

        # ------------------- Decision threshold ---------------------
        threshold = args.threshold
        if threshold is None:
            threshold = suggest_threshold(RandomForestClassifier(**params), x_train, y_train)
        mlflow.log_param("threshold", threshold)

        # ------------------- Train Model ----------------------------
        model = train_model(x_train, x_test, y_train, y_test, threshold, params=params)

        # ------------------- Evaluation -----------------------------
        evaluate_model(model, x_test, y_test, threshold)

        # ------------------- Save Model Artifact --------------------
        # Everything the API needs to rebuild the training features for one customer
        preprocessing_path = os.path.join(artifacts_dir, "preprocessing.pkl")
        joblib.dump({
            "feature_columns": X_features,
            "target_column": "churn",
            "categories": categories,
            "threshold": threshold,
        }, preprocessing_path)
        mlflow.log_artifact(preprocessing_path)

        model.n_jobs = 1  # one customer at a time when serving
        model_path = os.path.join(artifacts_dir, "model.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

if __name__ == "__main__":
    main()

