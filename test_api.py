import unittest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
sample = dict(tenure=4, MonthlyCharges=80, TotalCharges=320, Contract="Month-to-month",
              InternetService="Fiber optic", PaymentMethod="Electronic check",
              PaperlessBilling="Yes", TechSupport="No", OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", StreamingTV="No", StreamingMovies="No", PhoneService="Yes", MultipleLines="No")


class Tests(unittest.TestCase):
    def test_ui(self):
        self.assertEqual(client.get("/").status_code, 200)
        fields = client.get("/openapi.json").json()["components"]["schemas"]["Customer"]["properties"]
        self.assertEqual(set(fields), set(sample))
        for field in fields.values():
            self.assertTrue(field.get("enum") or field.get("examples"))

    def test_prediction(self):
        body = client.post("/predict", json=sample).json()
        self.assertEqual(body["model"], client.get("/health").json()["model"])
        self.assertTrue(0 <= body["churn_probability"] <= 1)
        self.assertEqual(body["predicted_churn"], body["churn_probability"] >= body["threshold"])

    def test_invalid(self):
        for update in [{"tenure": -1}, {"Contract": "invalid"}, {"InternetService": "No"}, {"Churn": "Yes"}]:
            self.assertEqual(client.post("/predict", json=sample | update).status_code, 422)

    def test_new_customer(self):
        self.assertEqual(client.post("/predict", json=sample | {"tenure": 0, "TotalCharges": 0}).status_code, 200)

    def test_mode(self):
        a = client.post("/predict?mode=standard", json=sample).json()
        b = client.post("/predict", json=sample).json()
        self.assertEqual(a["threshold"], .5)
        self.assertAlmostEqual(a["churn_probability"], b["churn_probability"])

    def test_usage(self):
        data = dict(failures=8, complaint=0, months=38, charge_band=0,
                    seconds=4370, calls=71, sms=5, contacts=17)
        self.assertEqual(len(client.post("/usage", json=data).json()["drivers"]), 3)
        self.assertEqual(client.post("/usage", json=data | {"complaint": 3}).status_code, 422)
