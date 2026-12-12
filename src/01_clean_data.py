# Step 1: Data cleaning
# Reads the raw csv, fixes the problems and saves a cleaned csv.

import pandas as pd
import numpy as np

df = pd.read_csv("data/fintech_savings_dormancy.csv")
print("Raw shape:", df.shape)

# ---- 1. duplicates ----
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate customer ids:", df["customer_id"].duplicated().sum())
df = df.drop_duplicates()

# ---- 2. missing values (before cleaning) ----
print("\nMissing values before:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# ---- 3. invalid values ----
# Age: a savings account holder should be an adult and not older than 100
bad_age = (df["age"] < 18) | (df["age"] > 100)
print("\nInvalid ages:", bad_age.sum())
df.loc[bad_age, "age"] = np.nan

# days_since_last_login = 999 is not a real number of days, it looks like a
# placeholder for "unknown", so treat it as missing
bad_login = df["days_since_last_login"] == 999
print("Login days = 999:", bad_login.sum())
df.loc[bad_login, "days_since_last_login"] = np.nan

# ---- 4. fill missing values ----
# numbers -> median (not affected by outliers)
num_cols = ["age", "annual_income_inr", "monthly_spend_inr",
            "average_balance_inr", "failed_payments_6m",
            "days_since_last_login"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# text columns -> most common value (mode)
for col in ["employment_type", "app_plan"]:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after:", df.isnull().sum().sum())

# ---- 5. outliers using the IQR method ----
# We do not delete these rows because rich customers are real customers.
# We cap the values at the IQR limits so they do not dominate the model.
outlier_cols = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]
print("\nOutliers found (IQR method):")
for col in outlier_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    count = ((df[col] < low) | (df[col] > high)).sum()
    print(f"  {col}: {count} outliers, limits {low:.0f} to {high:.0f}")
    df[col] = df[col].clip(lower=low, upper=high)

# ---- 6. data types ----
df["failed_payments_6m"] = df["failed_payments_6m"].astype(int)
df["days_since_last_login"] = df["days_since_last_login"].astype(int)
df["age"] = df["age"].astype(int)

# ---- 7. save ----
df.to_csv("data/cleaned_data.csv", index=False)
print("\nCleaned shape:", df.shape)
print("Saved to data/cleaned_data.csv")
