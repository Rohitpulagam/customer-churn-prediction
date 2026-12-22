import pandas as pd

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "TechSupport"]
ADDONS = ["OnlineSecurity","OnlineBackup","DeviceProtection","StreamingTV","StreamingMovies"]
CAT += ADDONS + ["PhoneService","MultipleLines"]


def engineer(frame):
    x = frame[NUM + CAT].copy()
    x["TotalCharges"] = pd.to_numeric(x.TotalCharges, errors="coerce")
    x["new_customer"] = (x.tenure <= 6).astype(int)
    x["charge_gap"] = x.MonthlyCharges - x.TotalCharges / x.tenure.replace(0, float("nan"))
    x["addons"] = x[ADDONS + ["TechSupport"]].eq("Yes").sum(axis=1)
    x["long_contract"] = x.Contract.ne("Month-to-month").astype(int)
    x["unprotected"] = (x.OnlineSecurity.eq("No") & x.TechSupport.eq("No")).astype(int)
    return x
