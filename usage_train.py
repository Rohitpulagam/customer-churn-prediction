"""Train a separate classifier for the UCI mobile usage schema."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             average_precision_score, roc_auc_score)
from xgboost import XGBClassifier


def train():
    data = pd.read_csv("usage.csv")
    x = data.iloc[:, :8].copy()
    x.columns = ["failures", "complaint", "months", "charge_band", "seconds",
                 "calls", "sms", "contacts"]
    y = data.Churn
    groups = pd.util.hash_pandas_object(x, index=False)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    tr, te = next(split.split(x, y, groups))
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[te])
    model = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=.08,
                          random_state=42, n_jobs=2)
    model.fit(x.iloc[tr], y.iloc[tr])
    scores = model.predict_proba(x.iloc[te])[:, 1]
    truth = y.iloc[te]
    result = dict(train=len(tr), test=len(te), profiles=groups.nunique(),
                  auc=roc_auc_score(truth, scores), ap=average_precision_score(truth, scores),
                  confusion=confusion_matrix(truth, scores >= .5).tolist(),
                  report=classification_report(truth, scores >= .5, output_dict=True))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/usage.json").write_text(json.dumps(result, indent=2))
    joblib.dump(model, "usage.joblib")
    print(result)


if __name__ == "__main__":
    train()
