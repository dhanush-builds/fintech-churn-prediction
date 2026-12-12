# FinTech Savings Account Dormancy and Customer Churn Prediction

A machine learning project that predicts which savings account customers are
likely to churn (become inactive) in the next 90 days, so the business can
contact them before they leave.

**Domain:** FinTech / Banking analytics  
**Tools:** Python, Pandas, Scikit-learn, Matplotlib, Seaborn, MySQL, Streamlit  
**Live app:** https://savings-churn-predictor.streamlit.app/

## 1. Problem statement
Customers slowly reduce their activity and then stop using the savings
account. If we only notice after they leave, we lose the chance to keep them.
The goal is to predict `churn_90d` (1 = churned within 90 days, 0 = stayed)
for each customer, find the reasons behind churn, and suggest retention actions.

## 2. Dataset
- 100,000 customers, 17 columns (age, region, income, tenure, transactions,
  balance, failed payments, support tickets, last login, etc.)
- Target: `churn_90d`. Only **5%** of customers churn (imbalanced data).

## 3. Project structure
```
data/        raw and cleaned csv
src/         python scripts (run in order 01 -> 05)
sql/         SQL queries
app/         Streamlit app
models/      saved model and settings
outputs/     charts, result tables, customer risk report
```

## 4. Method

### Data cleaning (`src/01_clean_data.py`)
- No duplicate rows or duplicate customer ids.
- Missing values in 7 columns. Numbers were filled with the **median**, text
  columns with the **mode**.
- Invalid values: 150 ages outside 18-100 and 9 rows with
  `days_since_last_login = 999` (a placeholder, not a real value) were treated
  as missing and filled.
- Outliers: found with the **IQR method** in income, spend and balance.
  Rows were kept, and the values were **capped** at the IQR limits.

### EDA (`src/02_eda.py`)
Main findings:
- Overall churn rate is 5%.
- **High risk_segment** customers churn at 12.3%, Low at 3.5%.
- Churn rises with failed payments: 3.5% with none, 12.8% with two, 36% with four.
- **New accounts** churn more: 8.6% for 0-12 months, 3.2% after 36 months.
- Customers with **auto-save** churn less (3.8% vs 5.7%).
- Premium plan customers churn less (4.2%) than Basic (5.2%).
- Region and employment type make only a small difference.

Charts are in `outputs/eda/`.

### Feature engineering (`src/features.py`)
- Three new features: `spend_per_transaction`, `balance_to_income`,
  `problem_count` (failed payments + support tickets).
- One-Hot Encoding for the 4 text columns, StandardScaler for numbers.
- Class imbalance handled with `class_weight="balanced"`.

### Train / validation / test split
- 80:20 stratified split, then 20% of the training part became a validation
  set. Result: 64% train, 16% validation, 20% test.
- The test set was used only once, at the end.

### Models (`src/03_train_models.py`)
Logistic Regression, Random Forest and Extra Trees, each inside a Pipeline.

## 5. Results

Validation set (threshold 0.5):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.6993 | 0.0980 | 0.6112 | 0.1689 | 0.7259 | 0.1659 |
| Random Forest | 0.7797 | 0.1146 | 0.5062 | 0.1869 | 0.7185 | 0.1664 |
| Extra Trees | 0.7744 | 0.1125 | 0.5100 | 0.1844 | 0.7114 | 0.1639 |

**Random Forest** was selected because it had the highest PR-AUC, the best
metric when the churn class is rare.

**Threshold tuning:** thresholds from 0.10 to 0.90 were tested on the
validation data. Missing a churner is worse than sending an offer to a
customer who would have stayed, so recall was weighted more (F2 score), with
precision kept above 10%. The chosen threshold is **0.5**.

Final test results (20,000 customers, threshold 0.5):

| Metric | Score |
|---|---|
| Accuracy | 0.7762 |
| Precision | 0.1156 |
| Recall | 0.5230 |
| F1-score | 0.1894 |
| ROC-AUC | 0.7310 |
| PR-AUC | 0.1808 |

Confusion matrix: 523 churners caught, 477 missed, 4,000 customers flagged
who would have stayed, 15,000 correctly left alone.

**What the numbers mean:** the model finds about half of the customers who
will churn. Precision looks low because only 5% of customers churn, but it is
still more than twice as good as picking customers at random (5%). ROC-AUC of
0.73 shows the model separates churners from non-churners reasonably well, not
perfectly. The data has limited signal, so a higher score is not expected.

Most important features: account tenure, total problems (failed payments +
tickets), failed payments, High risk segment, days since last login.

## 6. Customer risk report (`src/04_risk_report.py`)
Every customer gets a churn probability and a category:
High (probability >= 0.50), Medium (0.35 to 0.50), Low (below 0.35).
Saved in `outputs/customer_risk_report.csv`.

| Category | Customers | Real churn rate |
|---|---|---|
| High | 22,228 | 14.6% |
| Medium | 35,034 | 3.8% |
| Low | 42,738 | 1.0% |

The categories separate the customers well: High-risk customers churn 14
times more often than Low-risk customers. (The report scores all customers
with the final model, so it is slightly optimistic for customers that were
also used for training.)

## 7. SQL database (`src/05_load_mysql.py`, `sql/analysis_queries.sql`)
The cleaned data and the risk report are stored in MySQL (database
`fintech_churn`, tables `customers_cleaned` and `customer_risk_report`).
Eight SQL queries answer questions about churn by segment, plan, tenure and
risk category. The database password is kept in a `.env` file that is not
saved in git.

## 8. Business insights and recommendations
1. **Fix failed payments fast.** Churn grows quickly with each failed
   payment. Alert the customer and help them fix it.
2. **Support the first year.** Accounts under 12 months churn the most. Add
   an onboarding offer and check-ins in the first months.
3. **Push auto-save and savings goals.** Customers who use them churn less.
4. **Resolve support tickets quickly.** More tickets means more churn.
5. **Use the risk levels for campaigns.** Contact High-risk customers first
   with personal offers, send engagement messages to Medium-risk customers,
   and keep normal communication for Low-risk customers.
6. **Watch the cost.** The 0.5 threshold flags about 22% of customers. If the
   campaign budget is small, use a higher threshold (for example 0.65 flags
   only about 6% of customers with about 20% precision).

## 9. Conclusion
Random Forest was the best choice for this project (highest PR-AUC, fewer
false alarms than Logistic Regression, which has slightly higher recall).
The model gives the business a ranked list of customers at risk, and the
Streamlit app lets anyone enter one customer's details and see the churn
probability and risk level.

Limitations: moderate scores because churn is rare and the available features
are only weakly linked to it. More behaviour data (monthly activity trends,
deposit and withdrawal patterns) would likely improve the model.

## 10. How to run
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/01_clean_data.py
python src/02_eda.py
python src/03_train_models.py
python src/04_risk_report.py
python src/05_load_mysql.py      # needs MySQL and a .env file (see below)

streamlit run app/streamlit_app.py
```
`.env` file for the MySQL step:
```
DB_HOST=localhost
DB_USER=your_user
DB_PASSWORD=your_password
DB_NAME=fintech_churn
```
