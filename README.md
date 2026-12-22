# Customer Churn Prediction

[Live demo](https://customer-churn-prediction-wqx6.onrender.com/) · [API docs](https://customer-churn-prediction-wqx6.onrender.com/docs)

This app estimates how likely a telecom customer is to leave. Choose **Home services** to enter contract and billing details or **Mobile usage** to enter call history and complaints.

FastAPI serves two XGBoost models trained separately on [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and [UCI Iranian Churn](https://doi.org/10.24432/C5JW3Z) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Run locally

Use Python 3.12. Both trained models are included.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open [localhost:8000](http://localhost:8000).
