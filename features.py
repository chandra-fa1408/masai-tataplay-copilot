# Shared feature code for Part B and Part D
# Part B (src/common.py) and the Retention Copilot (copilot.py) both import from here,
# so a subscriber is turned into model features in exactly one place.

import pandas as pd

AS_OF = pd.Timestamp("2026-03-31")

NUMERIC = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]


def add_recharge_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days to a subscribers table.

    subs is a DataFrame with a subscriber_id column. rech is a DataFrame of
    recharges (recharge_date, status, subscriber_id). Only recharges up to
    2026-03-31 count. Subscribers with no recharge rows get 0 for both counts,
    and recency_days stays missing (NaN) if there is no successful recharge.
    """
    subs = subs.copy()
    rech = rech.copy()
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
