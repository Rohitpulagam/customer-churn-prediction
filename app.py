from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

app = FastAPI(title="Telco churn predictor")
name, pipeline, threshold = joblib.load("pipeline.joblib")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tenure: int = Field(ge=0, examples=[4])
    MonthlyCharges: float = Field(ge=0, examples=[80])
    TotalCharges: float = Field(ge=0, examples=[320])
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["Fiber optic", "DSL", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    PaperlessBilling: Literal["Yes", "No"]
    TechSupport: Literal["No", "Yes", "No internet service"]

    OnlineSecurity: Literal["No","Yes","No internet service"]
    OnlineBackup: Literal["No","Yes","No internet service"]
    DeviceProtection: Literal["No","Yes","No internet service"]
    StreamingTV: Literal["No","Yes","No internet service"]
    StreamingMovies: Literal["No","Yes","No internet service"]
    PhoneService: Literal["Yes","No"]
    MultipleLines: Literal["No","Yes","No phone service"]

    @model_validator(mode="after")
    def check_support(self):
        from features import ADDONS
        for key in ADDONS + ["TechSupport"]:
            if (self.InternetService == "No") != (getattr(self, key) == "No internet service"):
                raise ValueError(f"{key} must match internet availability")
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("Check phone service and multiple lines")
        return self


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    failures: int = Field(ge=0, examples=[8])
    complaint: int = Field(ge=0, le=1, examples=[0], title="Complaint (0 no, 1 yes)")
    months: int = Field(ge=0, examples=[38], title="Subscription months")
    charge_band: int = Field(ge=0, le=10, examples=[0], title="Charge band (0–10)")
    seconds: int = Field(ge=0, examples=[4370], title="Seconds of use")
    calls: int = Field(ge=0, examples=[71])
    sms: int = Field(ge=0, examples=[5], title="SMS count")
    contacts: int = Field(ge=0, examples=[17], title="Distinct numbers called")


usage = joblib.load("usage.joblib")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ready", "model": name, "tuned_threshold": threshold}


def explain(model, row, labels):
    import xgboost as xgb
    values = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    pairs = sorted(zip(labels, values), key=lambda pair: abs(pair[1]), reverse=True)
    return [{"feature": k.split("__")[-1], "log_odds": float(v)} for k, v in pairs[:3]]


@app.post("/predict")
def predict(customer: Customer, mode: Literal["recall", "standard"] = "recall"):
    row = pd.DataFrame([customer.model_dump()])
    score = float(pipeline.predict_proba(row)[0, 1])
    cut = threshold if mode == "recall" else .5
    drivers = []
    if name == "XGBoost":
        drivers = explain(pipeline[-1], pipeline[:-1].transform(row),
                          pipeline["prepare"].get_feature_names_out())
    return {"model": name, "churn_probability": score, "predicted_churn": score >= cut,
            "threshold": cut, "drivers": drivers}


@app.post("/usage")
def mobile(customer: Usage):
    row = pd.DataFrame([customer.model_dump()])
    score = float(usage.predict_proba(row)[0, 1])
    return {"model": "Mobile XGBoost", "churn_probability": score,
            "predicted_churn": score >= .5, "threshold": .5,
            "drivers": explain(usage, row, row.columns)}
