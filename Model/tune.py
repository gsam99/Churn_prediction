import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

def tune_model(X,Y,n_jobs=-1):
    # X has one row per customer, so stratified folds never share a customer.
    # PR-AUC does not depend on a cut-off; recall alone rewards flagging everyone.
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            "n_jobs": n_jobs,
            "random_state": 42,
        }
        model=RandomForestClassifier(**params)
        scores=cross_val_score(model,X,Y,cv=cv,scoring="average_precision")
        return scores.mean()
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=10)
    print("Best Parameters:",study.best_params)
    return study.best_params