# Part A task 5: run the four queries from sql/queries.sql

import sqlite3
import pandas as pd

pd.set_option("display.width", 200)

# read the sql file and cut it into the four queries
text = open("sql/queries.sql").read()
parts = text.split(";")
queries = []
for part in parts:
    if part.strip() != "":
        queries.append(part)

conn = sqlite3.connect("data/tataplay.db")

# ---- Q1 ----
print("--- Q1: revenue by plan ---")
q1 = pd.read_sql_query(queries[0], conn)
q1["avg_amount"] = q1["avg_amount"].round(2)
print(q1)

# check one row with pandas groupby (Premium)
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")
good = rech[rech["status"] == "success"]
recharges_with_subscribers = good.merge(subs, on="subscriber_id")
merged = recharges_with_subscribers.merge(plans, on="plan_id")
check = merged.groupby("plan_name")["amount_inr"].agg(["sum", "mean"])
check["subscribers"] = merged.groupby("plan_name")["subscriber_id"].nunique()
print("\npandas check for Premium:")
print(check.loc[["Premium"]].round(2))

# ---- Q2 ----
print("\n--- Q2: never successfully recharged ---")
q2 = pd.read_sql_query(queries[1], conn)
print("Subscribers:", len(q2))
print("With tenure_months = 0:", (q2["tenure_months"] == 0).sum())

# ---- Q3 ----
print("\n--- Q3: ranking within a city ---")
q3 = pd.read_sql_query(queries[2], conn)
rank_one = q3[q3["rnk"] == 1].groupby("city").size()
print("Subscribers with RANK() = 1 per city:")
print(rank_one)
row_one = q3[q3["row_num"] == 1].groupby("city").size()
print("\nSubscribers with ROW_NUMBER() = 1 per city:")
print(row_one)
print("\nKolkata first four rows:")
print(q3[q3["city"] == "Kolkata"].head(4))

# ---- Q4 ----
print("\n--- Q4: running total for TP00010 ---")
q4 = pd.read_sql_query(queries[3], conn)
print(q4)

conn.close()
