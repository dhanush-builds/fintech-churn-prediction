-- SQL queries on the cleaned data stored in MySQL
-- (table: customers_cleaned, risk table: customer_risk_report)

-- Q1: overall churn rate
SELECT COUNT(*) AS total_customers, SUM(churn_90d) AS churned, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned;

-- Q2: churn rate by risk segment
SELECT risk_segment, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned GROUP BY risk_segment ORDER BY churn_rate_pct DESC;

-- Q3: churn rate by app plan
SELECT app_plan, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned GROUP BY app_plan ORDER BY churn_rate_pct DESC;

-- Q4: effect of auto-save on churn
SELECT auto_save_enabled, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned GROUP BY auto_save_enabled;

-- Q5: churn rate by number of failed payments
SELECT failed_payments_6m, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned GROUP BY failed_payments_6m ORDER BY failed_payments_6m;

-- Q6: churn rate by account age group
SELECT CASE WHEN account_tenure_months <= 12 THEN '0-12 months' WHEN account_tenure_months <= 36 THEN '13-36 months' ELSE '37+ months' END AS tenure_group, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS churn_rate_pct FROM customers_cleaned GROUP BY tenure_group ORDER BY churn_rate_pct DESC;

-- Q7: customers in each risk category (from the model)
SELECT risk_category, COUNT(*) AS customers, ROUND(AVG(churn_90d) * 100, 2) AS actual_churn_pct FROM customer_risk_report GROUP BY risk_category ORDER BY actual_churn_pct DESC;

-- Q8: top 5 highest-risk customers with their details
SELECT r.customer_id, r.churn_probability, c.region, c.app_plan, c.account_tenure_months FROM customer_risk_report r JOIN customers_cleaned c ON r.customer_id = c.customer_id ORDER BY r.churn_probability DESC LIMIT 5;
