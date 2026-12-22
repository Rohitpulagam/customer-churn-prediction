# Customer churn prediction and model deployment

Run both trained models from this directory on Ubuntu x86-64 with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000 for the form or http://127.0.0.1:8000/docs for Swagger. Try the default profile, then change the contract to Two year. Changing an input shows model sensitivity, not a causal effect.

## Docker

With Docker running, stop any local server on port 8000 and run

```bash
docker build -t telco-churn .
docker run --rm -p 127.0.0.1:8000:8000 telco-churn
```

Check readiness with `curl http://127.0.0.1:8000/health`. For an individual prediction use

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "tenure":4,"MonthlyCharges":80,"TotalCharges":320,"Contract":"Month-to-month",
  "InternetService":"Fiber optic","PaymentMethod":"Electronic check",
  "PaperlessBilling":"Yes","TechSupport":"No","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","StreamingTV":"No","StreamingMovies":"No","PhoneService":"Yes","MultipleLines":"No"
}'
```

## Comparing alert policies

Choose Home services for IBM or Mobile usage for UCI and click Estimate churn. The form shows the uncalibrated score only. For alert policies and contributions, use the API via Swagger. The risk score stays the same. Only the alert changes. For instance, a 40% score triggers the tuned policy but stays below the standard 50% cutoff. The API accepts POST /predict?mode=standard or /predict?mode=recall (default). Version 2 requires seven additional fields, shown in the example above.

XGBoost's native TreeSHAP output gives the top three contributions by absolute magnitude in log odds. Positive values push the score up relative to the model baseline. One-hot indicators can contribute even when absent. For example, Contract_Two year can matter when someone is on a monthly contract. Contributions are neither percentages nor causal effects.

## Reproduce the experiments

Run both commands from this directory, then restart the server or rebuild the image. Only load trusted joblib artifacts.

```bash
python train.py
python usage_train.py
```

### Contracts and services

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) supplies telco.csv. The 15 inputs exclude customer ID and demographic fields. The seven additions cover phone service, multiple lines, online security, backup, device protection and two streaming services. Derived features include add-on count, contract duration indicator, early tenure, lack of security and support, and current charges minus historical monthly average. Blank totals and undefined averages are median-imputed. Numeric scaling and categorical encoding are fitted within each training fold.

![Training data](reports/segments.png)

With seed 42 the stratified split retains 5,634 records for training and 1,409 for testing. Each of three classifiers has four parameter settings evaluated over five folds. Mean validation ROC-AUC picks XGBoost (0.8492). For the selected configuration, five-fold out-of-fold training scores determine the threshold maximizing F1 subject to at least 70% recall. This is an illustrative outreach objective. Threshold selection uses no test labels. We reused the earlier test split for comparison, so these results need independent confirmation.

| Configuration | Test ROC-AUC | Precision | Recall | F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Previous 8-field XGBoost at 50% | .8401 | .640 | .508 | .566 | 107 |
| Logistic regression at 50% | .8454 | .649 | .529 | .583 | 107 |
| Random forest at 50% | .8438 | .668 | .505 | .575 | 94 |
| Expanded XGBoost at 50% | .8444 | .654 | .495 | .563 | 98 |
| Expanded XGBoost at 31.53% | .8444 | .532 | .762 | .626 | 251 |

The tuned policy flags 536 customers, catching 285 of 374 churners. The standard policy flags 283 and catches 185. Use the standard policy if outreach capacity is limited. The ranking improvement is small. Lowering the cutoff explains the recall gain.

![Confusion matrices and ROC curves](reports/evaluation.png)

See reports/results.json for average precision, counts and parameters, reports/thresholds.csv for the training tradeoffs and *_cv.csv for individual validation fits.

### Mobile usage

[Iranian Churn, UCI Machine Learning Repository (2020)](https://doi.org/10.24432/C5JW3Z), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The supplied CSV was renamed usage.csv. The records have different inputs and outcome definitions, so they are modeled separately. POST /usage accepts the following example.

```json
{"failures":8,"complaint":0,"months":38,"charge_band":0,"seconds":4370,"calls":71,"sms":5,"contacts":17}
```

The inputs describe call failures, complaint flag, subscription duration, ordinal charge band, use in seconds, call frequency, SMS frequency and distinct numbers called. Account status, calculated customer value, age and tariff fields are excluded. We keep matching eight-field profiles together using a stratified group split (2,781 distinct profiles, 2,523 training rows, 627 test rows). A fixed XGBoost model at 50% caught 80 of 97 churners with 19 false alarms. ROC-AUC was .975 and F1 was .816. See reports/usage.json. These figures cannot measure improvement over IBM because the populations differ.

Both experiments use historical samples and uncalibrated scores. Check performance on later cohorts and assess outreach costs before operational use.
