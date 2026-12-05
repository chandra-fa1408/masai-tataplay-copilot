# Part A tasks 3 and 4: clean subscribers and recharges
# No missing values are filled in here (imputation happens later in Part B)

import os
import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# ---------------- subscribers ----------------
print("--- Cleaning subscribers ---")
print("Rows at start:", len(subs))

# step 1: remove exact duplicate rows
subs = subs.drop_duplicates()
print("Rows after removing duplicates:", len(subs))

# step 2: city - trim spaces, ignore case (Pune, PUNE, pune are the same), then fix the six names
subs["city"] = subs["city"].str.strip().str.title()
city_fix = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
    "New Delhi": "Delhi",
    "Hyd": "Hyderabad",
}
subs["city"] = subs["city"].replace(city_fix)
print("\nCity counts:")
print(subs["city"].value_counts())

# step 3: auto_renew to Yes / No
subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower()
renew_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
subs["auto_renew"] = subs["auto_renew"].map(renew_map)
print("\nauto_renew counts:")
print(subs["auto_renew"].value_counts())

# step 4: age outside 10 to 100 becomes missing
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
print("\nAges set to missing:", bad_age.sum())
subs.loc[bad_age, "age"] = None

print("Missing age left:", subs["age"].isna().sum())
print("Missing payment_mode left:", subs["payment_mode"].isna().sum())
churned = subs["churned"].sum()
print("Churned:", churned, "(", round(churned / len(subs) * 100, 2), "%)")

# ---------------- recharges ----------------
print("\n--- Cleaning recharges ---")
print("Rows at start:", len(rech))

# step 1: remove exact duplicate rows
rech = rech.drop_duplicates()
print("Rows after removing duplicates:", len(rech))

# step 2: remove rows where the subscriber does not exist
known = rech["subscriber_id"].isin(subs["subscriber_id"])
print("Rows with unknown subscriber removed:", (~known).sum())
rech = rech[known].copy()
print("Rows left:", len(rech))

# step 3: status to lower case
rech["status"] = rech["status"].str.strip().str.lower()
print("\nStatus counts:")
print(rech["status"].value_counts())

# step 4: amount_inr to numbers, rebuild the ones that are text
amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
text_amount = amount.isna()
print("\nAmounts rebuilt:", text_amount.sum())

# look up each subscriber's monthly_recharge_inr
monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
rebuilt = rech["subscriber_id"].map(monthly)
amount[text_amount] = rebuilt[text_amount]
rech["amount_inr"] = amount

# step 5: recharge_date to a date
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.date

success_total = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print("Total successful recharge amount:", success_total)

# ---------------- save ----------------
os.makedirs("data/clean", exist_ok=True)
subs.to_csv("data/clean/subscribers.csv", index=False)
rech.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)
print("\nSaved 3 files in data/clean")
