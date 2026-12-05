# Part B task 4: baseline, simple models and overfitting (validation set only)

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from common import build_table, split_table, make_preprocessor, NUMERIC, CATEGORICAL

table = build_table()
train, val, test = split_table(table)

cols = NUMERIC + CATEGORICAL
X_train, y_train = train[cols], train["churned"]
X_val, y_val = val[cols], val["churned"]

# ---------- majority class baseline ----------
print("--- Majority-class baseline (always stays) ---")
base = DummyClassifier(strategy="most_frequent")
base.fit(X_train, y_train)
pred = base.predict(X_val)
print("accuracy", round(accuracy_score(y_val, pred), 3),
      " churn F1", round(f1_score(y_val, pred, zero_division=0), 3))

# ---------- logistic regression ----------
print("\n--- Logistic regression (validation) ---")
logit = Pipeline([
    ("pre", make_preprocessor()),
    ("model", LogisticRegression(max_iter=1000)),
])
logit.fit(X_train, y_train)
pred = logit.predict(X_val)
print("accuracy", round(accuracy_score(y_val, pred), 3),
      " precision", round(precision_score(y_val, pred), 3),
      " recall", round(recall_score(y_val, pred), 3),
      " F1", round(f1_score(y_val, pred), 3))

# ---------- unrestricted tree and default forest ----------
print("\n--- Overfitting check ---")
tree = Pipeline([
    ("pre", make_preprocessor()),
    ("model", DecisionTreeClassifier(random_state=42)),
])
forest = Pipeline([
    ("pre", make_preprocessor()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])
for name, model in [("Decision tree (no limit)", tree), ("Random forest (default)", forest)]:
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_f1 = f1_score(y_val, model.predict(X_val))
    print(name, ": train accuracy", round(train_acc, 3), " validation F1", round(val_f1, 3))

# ---------- sweep tree depth ----------
print("\n--- Decision tree max_depth sweep ---")
rows = []
for depth in range(1, 11):
    model = Pipeline([
        ("pre", make_preprocessor()),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
    ])
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_f1 = f1_score(y_val, model.predict(X_val))
    rows.append([depth, round(train_acc, 3), round(val_f1, 3)])
sweep = pd.DataFrame(rows, columns=["max_depth", "train_accuracy", "validation_F1"])
print(sweep.to_string(index=False))
