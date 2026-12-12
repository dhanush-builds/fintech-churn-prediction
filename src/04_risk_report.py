# Step 4: Customer churn risk report
# Gives every customer a churn probability and a risk category
# (High / Medium / Low) and saves it as a csv.

import json
import joblib
import pandas as pd

from features import add_features, risk_category, CAT_COLS, NUM_COLS

model = joblib.load("models/churn_model.joblib")
info = json.load(open("models/model_info.json"))
threshold = info["threshold"]

df = pd.read_csv("data/cleaned_data.csv")
data = add_features(df)

# churn probability for every customer
df["churn_probability"] = model.predict_proba(data[CAT_COLS + NUM_COLS])[:, 1].round(4)
df["risk_category"] = df["churn_probability"].apply(
    lambda p: risk_category(p, threshold))

report = df[["customer_id", "churn_probability", "risk_category",
             "failed_payments_6m", "support_tickets_6m",
             "account_tenure_months", "days_since_last_login",
             "auto_save_enabled", "churn_90d"]]
report = report.sort_values("churn_probability", ascending=False)
report.to_csv("outputs/customer_risk_report.csv", index=False)

# how many customers in each group, and how many really churned
summary = df.groupby("risk_category").agg(
    customers=("customer_id", "count"),
    actual_churn_rate=("churn_90d", "mean"))
summary["actual_churn_rate"] = (summary["actual_churn_rate"] * 100).round(2)
summary = summary.reindex(["High", "Medium", "Low"])
print(summary)
print("\nTop 5 highest-risk customers:")
print(report.head(5).to_string(index=False))
print("\nSaved outputs/customer_risk_report.csv")
