# Streamlit app: FinTech savings account churn prediction
# Run with:  streamlit run app/streamlit_app.py

import sys
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# project folder, so the app works from any place it is started
BASE = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE / "src"))
from features import add_features, risk_category, CAT_COLS, NUM_COLS

st.set_page_config(page_title="Churn Prediction", page_icon="🏦", layout="wide")


# load the model only once (not on every click)
@st.cache_resource
def load_model():
    model = joblib.load(BASE / "models" / "churn_model.joblib")
    info = json.load(open(BASE / "models" / "model_info.json"))
    return model, info


model, info = load_model()
threshold = info["threshold"]

st.title("FinTech Savings Account Churn Prediction")
st.write("Predicts whether a customer is likely to churn in the next 90 days.")

page = st.sidebar.radio("Go to", ["Predict churn", "Insights", "Model results"])
st.sidebar.write(f"Model: **{info['best_model']}**")
st.sidebar.write(f"Threshold: **{threshold}**")

# ------------------------------------------------------------------
# Page 1: predict for one customer
# ------------------------------------------------------------------
if page == "Predict churn":
    st.header("Enter customer details")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 18, 100, 35)
        region = st.selectbox("Region", ["Metro", "Tier 1", "Tier 2", "Rural"])
        employment = st.selectbox("Employment type", [
            "Salaried", "Self-employed", "Gig/Contract", "Unemployed", "Student"])
        income = st.number_input("Annual income (INR)", 12000, 2000000, 50000, step=1000)
        tenure = st.number_input("Account tenure (months)", 1, 72, 24)
        plan = st.selectbox("App plan", ["Basic", "Plus", "Premium"])
    with col2:
        risk_seg = st.selectbox("Risk segment", ["Low", "Medium", "High"])
        transactions = st.number_input("Monthly transactions", 0, 50, 7)
        spend = st.number_input("Monthly spend (INR)", 0.0, 50000.0, 700.0, step=50.0)
        balance = st.number_input("Average balance (INR)", 0.0, 800000.0, 7000.0, step=500.0)
    with col3:
        failed = st.number_input("Failed payments (last 6 months)", 0, 10, 0)
        tickets = st.number_input("Support tickets (last 6 months)", 0, 10, 0)
        last_login = st.number_input("Days since last login", 0, 365, 9)
        goal = st.selectbox("Has savings goal?", ["No", "Yes"])
        auto_save = st.selectbox("Auto-save enabled?", ["No", "Yes"])

    if st.button("Predict churn risk"):
        customer = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment,
            "annual_income_inr": income, "account_tenure_months": tenure,
            "app_plan": plan, "risk_segment": risk_seg,
            "monthly_transactions": transactions, "monthly_spend_inr": spend,
            "average_balance_inr": balance, "failed_payments_6m": failed,
            "support_tickets_6m": tickets, "days_since_last_login": last_login,
            "has_savings_goal": 1 if goal == "Yes" else 0,
            "auto_save_enabled": 1 if auto_save == "Yes" else 0,
        }])
        customer = add_features(customer)
        prob = model.predict_proba(customer[CAT_COLS + NUM_COLS])[0, 1]
        category = risk_category(prob, threshold)

        st.subheader("Result")
        c1, c2 = st.columns(2)
        c1.metric("Churn probability", f"{prob * 100:.1f}%")
        c2.metric("Risk category", category)
        st.progress(min(float(prob), 1.0))

        if category == "High":
            st.error("High risk: this customer needs attention now.")
            st.write("- Call or message the customer and offer a personal incentive.")
            st.write("- Check and fix failed payments and open support tickets.")
            st.write("- Offer help to turn on auto-save and set a savings goal.")
        elif category == "Medium":
            st.warning("Medium risk: keep an eye on this customer.")
            st.write("- Send engagement messages and app feature tips.")
            st.write("- Suggest a savings goal or auto-save to build the habit.")
        else:
            st.success("Low risk: the customer looks stable.")
            st.write("- Normal communication is enough.")
            st.write("- Good candidate for a referral or plan upgrade offer.")

# ------------------------------------------------------------------
# Page 2: insights from EDA and the risk report
# ------------------------------------------------------------------
elif page == "Insights":
    st.header("Business insights")

    report_file = BASE / "outputs" / "customer_risk_report.csv"
    if report_file.exists():
        report = pd.read_csv(report_file)
        st.subheader("Customers by risk category")
        counts = report["risk_category"].value_counts().reindex(["High", "Medium", "Low"])
        st.bar_chart(counts)

        st.subheader("Actual churn rate in each category (%)")
        rate = (report.groupby("risk_category")["churn_90d"].mean() * 100).round(2)
        st.bar_chart(rate.reindex(["High", "Medium", "Low"]))

        st.subheader("Top 20 highest-risk customers")
        st.dataframe(report.head(20), width="stretch")

    st.subheader("What we found in the EDA")
    st.write("- Only about **5%** of customers churn, so the data is imbalanced.")
    st.write("- Customers in the **High** risk segment churn the most (about 12%).")
    st.write("- Churned customers had **more failed payments and support tickets**.")
    st.write("- **Newer accounts** (short tenure) churn more than older accounts.")
    st.write("- Customers with **auto-save** or a **savings goal** churn less.")

    eda = BASE / "outputs" / "eda"
    if (eda / "02_churn_by_category.png").exists():
        st.image(str(eda / "02_churn_by_category.png"), caption="Churn rate by category")
        st.image(str(eda / "05_correlation.png"), caption="Correlation heatmap")

    st.subheader("Retention recommendations")
    st.write("1. Fix failed payments quickly and solve support tickets fast.")
    st.write("2. Give new customers an onboarding offer in the first months.")
    st.write("3. Encourage auto-save and savings goals inside the app.")
    st.write("4. Contact High-risk customers first, then Medium-risk customers.")

# ------------------------------------------------------------------
# Page 3: model results
# ------------------------------------------------------------------
else:
    st.header("Model results")
    out = BASE / "outputs" / "model"

    st.subheader(f"Final test scores ({info['best_model']}, threshold {threshold})")
    st.table(pd.DataFrame(info["test_scores"], index=["score"]).T)

    st.subheader("All models on the test set")
    st.dataframe(pd.read_csv(out / "test_results_all_models.csv", index_col=0))

    st.subheader("Threshold table (validation data)")
    st.dataframe(pd.read_csv(out / "threshold_table.csv"))

    left, right = st.columns(2)
    left.image(str(out / "confusion_matrix.png"), caption="Confusion matrix")
    right.image(str(out / "feature_importance.png"), caption="Top features")
    left.image(str(out / "roc_curve.png"), caption="ROC curve")
    right.image(str(out / "pr_curve.png"), caption="Precision-Recall curve")
