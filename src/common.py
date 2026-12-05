# Part B shared code: build the modelling table, split it, make the preprocessor
# Every Part B script imports this file so they all use the same data and split

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

AS_OF = pd.Timestamp("2026-03-31")

NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKY_NUMERIC = ["next_cycle_recharge_inr"]
LEAKY_CATEGORICAL = ["closure_request_logged"]


def build_table():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

    # only recharges up to 2026-03-31
    rech = rech[rech["recharge_date"] <= AS_OF]

    success = rech[rech["status"] == "success"]
    failed = rech[rech["status"] == "failed"]

    n_success = success.groupby("subscriber_id").size()
    n_failed = failed.groupby("subscriber_id").size()
    last_success = success.groupby("subscriber_id")["recharge_date"].max()
    recency = (AS_OF - last_success).dt.days

    subs["n_success_6m"] = subs["subscriber_id"].map(n_success).fillna(0)
    subs["n_failed_6m"] = subs["subscriber_id"].map(n_failed).fillna(0)
    subs["recency_days"] = subs["subscriber_id"].map(recency)  # stays missing if none
    return subs


def split_table(table):
    # step 1: hold out 20% as the test set
    train_val, test = train_test_split(
        table, test_size=0.2, stratify=table["churned"], random_state=42)
    # step 2: split the rest into train and validation (25% of 80% = 20% overall)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=train_val["churned"], random_state=42)
    return train, val, test


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])
