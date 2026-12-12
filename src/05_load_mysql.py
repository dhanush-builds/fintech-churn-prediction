# Step 5: Store the cleaned data in MySQL and run the SQL queries.
# The database login is read from the .env file (not saved in git).

import pandas as pd
from sqlalchemy import create_engine, text


def read_env(path=".env"):
    settings = {}
    for line in open(path):
        if "=" in line:
            key, value = line.strip().split("=", 1)
            settings[key] = value
    return settings


env = read_env()
url = (f"mysql+pymysql://{env['DB_USER']}:{env['DB_PASSWORD']}"
       f"@{env['DB_HOST']}/{env['DB_NAME']}")
engine = create_engine(url)

# load the two csv files into MySQL tables
cleaned = pd.read_csv("data/cleaned_data.csv")
cleaned.to_sql("customers_cleaned", engine, if_exists="replace",
               index=False, chunksize=5000)
risk = pd.read_csv("outputs/customer_risk_report.csv")
risk.to_sql("customer_risk_report", engine, if_exists="replace",
            index=False, chunksize=5000)

with engine.connect() as conn:
    n1 = conn.execute(text("SELECT COUNT(*) FROM customers_cleaned")).scalar()
    n2 = conn.execute(text("SELECT COUNT(*) FROM customer_risk_report")).scalar()
print(f"customers_cleaned rows: {n1}, customer_risk_report rows: {n2}")

# run every query from the sql file
sql_text = open("sql/analysis_queries.sql").read()
for block in sql_text.split(";"):
    lines = [l for l in block.strip().splitlines()]
    if not lines or not any(l.strip() and not l.startswith("--") for l in lines):
        continue
    title = lines[0] if lines[0].startswith("--") else "query"
    query = "\n".join(l for l in lines if not l.startswith("--"))
    print("\n" + title)
    print(pd.read_sql(text(query), engine).to_string(index=False))
