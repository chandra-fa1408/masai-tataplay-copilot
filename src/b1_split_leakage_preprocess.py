# Part B tasks 1, 2 and 3: class balance, features, split, leakage test, preprocessing

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from common import (build_table, split_table, make_preprocessor,
                    NUMERIC, CATEGORICAL, LEAKY_NUMERIC, LEAKY_CATEGORICAL)

table = build_table()

# ---------- task 1: class balance ----------
print("--- Class balance ---")
n_churn = table["churned"].sum()
print("Churned:", n_churn, "of", len(table), "(", round(n_churn / len(table) * 100, 2), "%)")

# ---------- task 2: modelling table and split ----------
print("\n--- Modelling table ---")
print("recency_days missing:", table["recency_days"].isna().sum())
print("Numeric features:", len(NUMERIC), " Categorical features:", len(CATEGORICAL))

train, val, test = split_table(table)
print("\n--- Split ---")
for name, part in [("train", train), ("validation", val), ("test", test)]:
    print(name, "rows:", len(part), " churners:", part["churned"].sum())

# ---------- task 2c: leakage experiment ----------
print("\n--- Leakage experiment (validation set) ---")
y_train = train["churned"]
y_val = val["churned"]


def run_forest(numeric, categorical):
    pre = make_preprocessor(numeric, categorical)
    model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    cols = numeric + categorical
    model.fit(train[cols], y_train)
    pred = model.predict(val[cols])
    return accuracy_score(y_val, pred), f1_score(y_val, pred)


acc, f1 = run_forest(NUMERIC + LEAKY_NUMERIC, CATEGORICAL + LEAKY_CATEGORICAL)
print("With the two leaky columns:    accuracy", round(acc, 3), " churn F1", round(f1, 3))
acc, f1 = run_forest(NUMERIC, CATEGORICAL)
print("Without the two leaky columns: accuracy", round(acc, 3), " churn F1", round(f1, 3))

# ---------- task 3: preprocessing fitted on train only ----------
print("\n--- Preprocessing (fit on training rows only) ---")
pre = make_preprocessor()
X_train_t = pre.fit_transform(train[NUMERIC + CATEGORICAL])
print("Output columns:", X_train_t.shape[1])

num_pipe = pre.named_transformers_["num"]
age_position = NUMERIC.index("age")
tenure_position = NUMERIC.index("tenure_months")
print("Median age learned by imputer:", num_pipe.named_steps["impute"].statistics_[age_position])
print("Mean tenure learned by scaler:", round(num_pipe.named_steps["scale"].mean_[tenure_position], 2))
print("Mean tenure in full data:", round(table["tenure_months"].mean(), 2))

# no missing values after transform (the test set is not touched here)
for name, part in [("train", train), ("validation", val)]:
    out = pre.transform(part[NUMERIC + CATEGORICAL])
    out = out.toarray() if hasattr(out, "toarray") else out
    print("Missing values after transform in", name, ":", int(np.isnan(out).sum()))
