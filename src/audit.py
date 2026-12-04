# Part A task 2: audit the raw data
# I am only looking at the data here, not changing it

import pandas as pd

# step 1: load the two files
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

# step 2: shape of each table
print("Subscribers shape:", subs.shape)
print("Recharges shape:", rech.shape)

# step 3: data types of each column
print("\nSubscribers data types:")
print(subs.dtypes)
print("\nRecharges data types:")
print(rech.dtypes)

# step 4: missing values (count and percentage)
subs_missing = subs.isna().sum()
subs_missing_pct = subs.isna().mean() * 100
print("\nSubscribers missing count:")
print(subs_missing)
print("\nSubscribers missing percentage:")
print(subs_missing_pct.round(2))

rech_missing = rech.isna().sum()
rech_missing_pct = rech.isna().mean() * 100
print("\nRecharges missing count:")
print(rech_missing)
print("\nRecharges missing percentage:")
print(rech_missing_pct.round(2))

# step 5: subscribers figures
print("\n--- Subscribers figures ---")

rows = len(subs)
print("Rows:", rows)

dups = subs.duplicated().sum()
print("Exact duplicate rows:", dups)

distinct_ids = subs["subscriber_id"].nunique()
print("Distinct subscriber_id:", distinct_ids)

blank_age = subs["age"].isna().sum()
print("Blank age:", blank_age)

# age outside 10 to 100 (blank ages should not be counted here)
too_young = subs[subs["age"] < 10]
too_old = subs[subs["age"] > 100]
bad_age = len(too_young) + len(too_old)
print("Age outside 10-100:", bad_age)

blank_payment = subs["payment_mode"].isna().sum()
print("Blank payment_mode:", blank_payment)

city_spellings = subs["city"].nunique()
print("Distinct raw city spellings:", city_spellings)

renew_spellings = subs["auto_renew"].nunique()
print("Distinct raw auto_renew spellings:", renew_spellings)

blank_next = subs["next_cycle_recharge_inr"].isna().sum()
print("Blank next_cycle_recharge_inr:", blank_next)

# step 6: recharges figures
print("\n--- Recharges figures ---")

rows2 = len(rech)
print("Rows:", rows2)

dups2 = rech.duplicated().sum()
print("Exact duplicate rows:", dups2)

distinct_rids = rech["recharge_id"].nunique()
print("Distinct recharge_id:", distinct_rids)

# try to turn amount into numbers, the ones that fail become NaN
# I do not count the ones that were already blank (there are none anyway)
amount_as_number = pd.to_numeric(rech["amount_inr"], errors="coerce")
not_number = amount_as_number.isna() & rech["amount_inr"].notna()
print("amount_inr not plain numbers:", not_number.sum())

status_spellings = rech["status"].nunique()
print("Distinct raw status spellings:", status_spellings)

# subscriber ids in recharges that are not in subscribers
known = rech["subscriber_id"].isin(subs["subscriber_id"])
orphans = (~known).sum()
print("Rows with subscriber_id not in subscribers:", orphans)
