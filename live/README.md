# Live churn predictor

Change an energy customer's details and see their risk of leaving update live. A FastAPI service with a one-page interface, packaged with Docker.

## How well it works

Measured once on 2,922 customers held out from training, 284 of whom left:

| Measure | Result |
|---|---|
| Customers flagged (about the riskiest fifth) | 590 |
| Leavers reached | 129 of 284 (45%) |
| Flagged customers who left | 22%, against 9.7% overall |
| ROC AUC | 0.70 |

Churn is hard to predict from this data. Customers it flags are about twice as likely to leave as average; it can't say for certain who will leave.

Training uses one row per customer, so nobody appears in both the training and test sets. The model was chosen by cross-validation before the test set was used.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Or with Docker:

```bash
docker build -t churn-live .
docker run -p 8000:8000 churn-live
```

Open http://localhost:8000. The API docs are at `/docs`.

## Deploy on Render

Create a Web Service from this repository with:

- **Root directory:** `live`
- **Language:** Docker
- **Instance type:** Free
- **Health check path:** `/health`

## Retrain

```bash
python train.py path/to/Data
```

The folder needs `client_data.csv` and `price_data.csv`. This rewrites `model.joblib` and `metrics.json`.

## Test

```bash
pip install pytest httpx
pytest
```
