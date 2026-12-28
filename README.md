# Energy customer churn prediction

Predicts which energy customers are likely to leave, from their contract, usage and a year of monthly prices. A random forest is trained with scikit-learn, tuned with Optuna and tracked in MLflow, then served with FastAPI and a small Gradio form.

The data covers 14,606 customers, of whom 9.7% churned.

A simplified public demo with its own page, API and smaller model is in [`live/`](live/).

## Results

Measured on 2,922 customers the model never saw (284 churned). A random ranking would score a PR-AUC of 0.10.

| Metric | Value |
|---|---|
| PR-AUC | 0.26 |
| Recall at the 0.19 threshold | 0.34 (96 of 284 churners caught) |
| Precision at the 0.19 threshold | 0.25 (388 customers flagged) |

The threshold is chosen by best F1 on out-of-fold predictions for the training customers, so the test set plays no part in it. This is a modest model: it ranks customers better than chance, but most flagged customers would have stayed.

### The leak behind an earlier "100% recall"

An earlier version reported recall 1.00 and precision 0.99. Joining the monthly prices back onto the customers repeated each customer about 12 times, and a random row split then put every test customer in the training set as well. The model was recognising customers, not predicting churn. Runs from before the fix are still in `mlflow.db`.

The feature table now has one row per customer, the split refuses repeated ids, and the tests check that no customer is in both sets.

## Run it

Python 3.12.

```bash
pip install -r requirements.txt
uvicorn src.app.main:app --port 8000     # API, docs at http://localhost:8000/docs
python src/app/UI.py                     # form at http://localhost:7860, in a second terminal
```

Or with Docker:

```bash
docker build -t churn-prediction .
docker run -p 8000:8000 -p 7860:7860 churn-prediction
```

## API

`POST /predict` takes:

- `client`: the contract and usage fields.
- `price`: the monthly price history, ideally January to December. A single month also works.
- `price_change` (optional): the January minus December price change. Send it when you only have one month, otherwise the change counts as 0.

```json
{"prediction": 1, "probability": 0.31, "threshold": 0.2}
```

`prediction` is 1 when `probability` reaches `threshold`. The values above only show the format.

## Train and test

```bash
pip install -r requirements-train.txt
python Script/pipeline_building.py --client_file client_data.csv --price_file price_data.csv
pytest tests
```

Add `--tune` to search hyperparameters again, `--threshold 0.3` to set the cut-off yourself, or `--n_jobs 4` to limit CPU use. Training rewrites `artifacts/` and `Data/final_data.csv`, and logs a run to `mlflow.db`.

## Layout

| Path | Contents |
|---|---|
| `data_load/` | Loading and feature building, shared by training and the API |
| `Model/` | Tuning, training, threshold choice and evaluation |
| `Script/pipeline_building.py` | The training pipeline |
| `src/app/` | FastAPI service and Gradio form |
| `artifacts/` | Trained model, feature list, categories and threshold |
| `EDA.ipynb`, `Model_building.ipynb` | Original exploration |
