# Part A task 5: write the three clean tables into a new sqlite database

import os
import sqlite3
import pandas as pd

# start from a fresh file each time
if os.path.exists("data/tataplay.db"):
    os.remove("data/tataplay.db")

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

conn = sqlite3.connect("data/tataplay.db")
subs.to_sql("subscribers", conn, index=False)
rech.to_sql("recharges", conn, index=False)
plans.to_sql("plans", conn, index=False)

for table in ["subscribers", "recharges", "plans"]:
    n = conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
    print(table, "rows:", n)

conn.close()
