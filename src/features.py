# Feature engineering helper.
# Used by the training script and by the Streamlit app, so both
# create exactly the same columns.

import numpy as np

# columns that are text -> will be One-Hot encoded
CAT_COLS = ["region", "employment_type", "app_plan", "risk_segment"]

# columns that are numbers -> will be scaled with StandardScaler
NUM_COLS = ["age", "annual_income_inr", "account_tenure_months",
            "monthly_transactions", "monthly_spend_inr",
            "average_balance_inr", "failed_payments_6m",
            "support_tickets_6m", "days_since_last_login",
            "has_savings_goal", "auto_save_enabled",
            # new columns made in add_features()
            "spend_per_transaction", "balance_to_income",
            "problem_count"]


def risk_category(prob, threshold):
    # High   : probability is at or above the chosen threshold
    # Medium : probability is between 0.35 and the threshold
    # Low    : probability is below 0.35
    if prob >= threshold:
        return "High"
    elif prob >= 0.35:
        return "Medium"
    else:
        return "Low"


def add_features(df):
    df = df.copy()

    # how much the customer spends in one transaction
    # (+1 so we never divide by zero)
    df["spend_per_transaction"] = df["monthly_spend_inr"] / (df["monthly_transactions"] + 1)

    # balance compared to yearly income
    df["balance_to_income"] = df["average_balance_inr"] / df["annual_income_inr"]

    # failed payments + support tickets = total "problems" faced
    df["problem_count"] = df["failed_payments_6m"] + df["support_tickets_6m"]

    return df
