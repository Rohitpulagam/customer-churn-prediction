import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from features import NUM, CAT, engineer

SEED = 42


def explore(x, y):
    data = engineer(x).assign(churn=y)
    data.describe(include="all").T.to_csv("reports/summary.csv")
    data.isna().sum().to_csv("reports/missing.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, key in zip(axes, ["Contract", "InternetService", "new_customer"]):
        rates = data.groupby(key).churn.agg(["mean", "size"])
        rates.to_csv(f"reports/{key}.csv")
        rates.index = rates.index.map(str)
        if key == "new_customer":
            rates.index = ["Over 6 months", "0–6 months"]
        sns.barplot(x=rates.index, y=rates["mean"] * 100, color="#138779", ax=ax)
        ax.set(xlabel="", ylabel="Churn (%)", ylim=(0, 60))
        ax.bar_label(ax.containers[0], fmt="%.1f%%")
    fig.suptitle("Observed churn by customer segment • training sample")
    fig.savefig("reports/segments.png", dpi=150)
    plt.close(fig)


def train():
    raw = pd.read_csv("telco.csv")
    assert raw.customerID.is_unique and set(raw.Churn) == {"Yes", "No"}
    x, test, y, truth = train_test_split(
        raw[NUM + CAT], raw.Churn.eq("Yes").astype(int),
        test_size=.2, random_state=SEED, stratify=raw.Churn)
    explore(x, y)
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         NUM + ["new_customer", "charge_gap", "addons", "long_contract", "unprotected"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [.01, .1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(n_estimators=120, random_state=SEED),
                          {"max_depth": [6, None], "min_samples_leaf": [3, 15]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=2, learning_rate=.06),
                    {"max_depth": [2, 4], "n_estimators": [80, 160]})}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    searches = {}
    for name, (model, grid) in candidates.items():
        pipe = Pipeline([("features", FunctionTransformer(engineer)),
                         ("prepare", prep), ("model", model)])
        search = GridSearchCV(pipe, {"model__"+k: v for k, v in grid.items()},
                              scoring="roc_auc", cv=cv, error_score="raise")
        searches[name] = search.fit(x, y)
        pd.DataFrame(search.cv_results_).to_csv(f"reports/{name}_cv.csv", index=False)
    winner = max(searches, key=lambda k: searches[k].best_score_)
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import precision_recall_curve, average_precision_score
    oof = cross_val_predict(searches[winner].best_estimator_, x, y, cv=cv,
                            method="predict_proba")[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, oof)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-10)
    idx = np.argmax(np.where(recall[:-1] >= .70, f1[:-1], -1))
    threshold = float(thresholds[idx])
    pd.DataFrame(dict(threshold=thresholds, precision=precision[:-1],
                      recall=recall[:-1], f1=f1[:-1])).to_csv("reports/thresholds.csv", index=False)
    rows = []
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), layout="constrained")
    for ax, (name, search) in zip(axes, list(searches.items()) + [(winner+" tuned", searches[winner])]):
        scores = search.predict_proba(test)[:, 1]
        cut = threshold if name.endswith(" tuned") else .5
        pred = (scores >= cut).astype(int)
        matrix = confusion_matrix(truth, pred)
        rows.append(dict(model=name, threshold=cut, ap=average_precision_score(truth,scores), cv_auc=search.best_score_, test_auc=roc_auc_score(truth, scores),
                         precision=precision_score(truth, pred), recall=recall_score(truth, pred),
                         f1=f1_score(truth, pred), tn=int(matrix[0,0]), fp=int(matrix[0,1]),
                         fn=int(matrix[1,0]), tp=int(matrix[1,1]), params=search.best_params_))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="BuGn", cbar=False, ax=ax,
                    xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
        if cut == .5:
            RocCurveDisplay.from_predictions(truth, scores, name=name, ax=axes[-1])
    axes[-1].plot([0, 1], [0, 1], "k--")
    axes[-1].legend(fontsize=8)
    fig.savefig("reports/evaluation.png", dpi=150)
    print(pd.DataFrame(rows).to_string(index=False))
    with open("reports/results.json", "w") as f:
        json.dump(dict(selected=winner, train=len(x), test=len(test), models=rows), f, indent=2)
    joblib.dump((winner, searches[winner].best_estimator_, threshold), "pipeline.joblib", compress=3)


if __name__ == "__main__":
    from pathlib import Path
    Path("reports").mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    train()
