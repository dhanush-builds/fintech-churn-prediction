# Step 2: Exploratory Data Analysis (EDA)
# Makes charts (saved in outputs/eda) and prints the main findings.

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up window
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs/eda", exist_ok=True)
df = pd.read_csv("data/cleaned_data.csv")

# ---- 1. overall churn rate ----
churn_rate = df["churn_90d"].mean() * 100
print(f"Overall churn rate: {churn_rate:.2f}%")
print(df["churn_90d"].value_counts())

plt.figure(figsize=(5, 4))
sns.countplot(x="churn_90d", data=df)
plt.title("Churn vs Not churn")
plt.savefig("outputs/eda/01_churn_count.png", bbox_inches="tight")
plt.close()

# ---- 2. churn rate by category columns ----
cat_cols = ["region", "employment_type", "app_plan", "risk_segment"]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flatten(), cat_cols):
    rate = df.groupby(col)["churn_90d"].mean() * 100
    print(f"\nChurn rate (%) by {col}:")
    print(rate.round(2).sort_values(ascending=False))
    rate.plot(kind="bar", ax=ax)
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("churn %")
plt.tight_layout()
plt.savefig("outputs/eda/02_churn_by_category.png")
plt.close()

# ---- 3. churn rate by 0/1 columns ----
for col in ["has_savings_goal", "auto_save_enabled"]:
    rate = df.groupby(col)["churn_90d"].mean() * 100
    print(f"\nChurn rate (%) by {col}:")
    print(rate.round(2))

# ---- 4. numeric columns: churned vs not churned ----
num_cols = ["age", "annual_income_inr", "account_tenure_months",
            "monthly_transactions", "monthly_spend_inr",
            "average_balance_inr", "failed_payments_6m",
            "support_tickets_6m", "days_since_last_login"]
print("\nAverage of numeric columns (0 = stayed, 1 = churned):")
print(df.groupby("churn_90d")[num_cols].mean().round(1).T)

fig, axes = plt.subplots(3, 3, figsize=(14, 11))
for ax, col in zip(axes.flatten(), num_cols):
    sns.boxplot(x="churn_90d", y=col, data=df, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig("outputs/eda/03_numeric_vs_churn.png")
plt.close()

# ---- 5. distributions ----
df[num_cols].hist(figsize=(14, 10), bins=30)
plt.tight_layout()
plt.savefig("outputs/eda/04_distributions.png")
plt.close()

# ---- 6. correlation ----
corr = df[num_cols + ["has_savings_goal", "auto_save_enabled",
                      "churn_90d"]].corr()
print("\nCorrelation of each column with churn:")
print(corr["churn_90d"].drop("churn_90d").round(3).sort_values())

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.savefig("outputs/eda/05_correlation.png", bbox_inches="tight")
plt.close()

print("\nCharts saved in outputs/eda/")
