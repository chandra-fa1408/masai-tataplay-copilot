# Part B tasks 5, 6 and 7: tune with cross-validation, choose threshold by cost,
# evaluate once on the test set, explain, save and score

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from common import build_table, split_table, make_preprocessor, NUMERIC, CATEGORICAL

MISS_COST = 1200   # a churner we did not flag
OFFER_COST = 300   # an offer to someone who would have stayed

table = build_table()
train, val, test = split_table(table)

cols = NUMERIC + CATEGORICAL
X_train, y_train = train[cols], train["churned"]
X_val, y_val = val[cols], val["churned"]
X_test, y_test = test[cols], test["churned"]

# ============ task 5: tune with cross-validation (training rows only) ============
print("--- Task 5: GridSearchCV on the training rows ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logit_pipe = Pipeline([
    ("pre", make_preprocessor()),
    ("model", LogisticRegression(max_iter=1000)),
])
logit_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}

forest_pipe = Pipeline([
    ("pre", make_preprocessor()),
    ("model", RandomForestClassifier(random_state=42)),
])
forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5],
}

searches = {}
for name, pipe, grid in [("Logistic regression", logit_pipe, logit_grid),
                         ("Random forest", forest_pipe, forest_grid)]:
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv)
    search.fit(X_train, y_train)
    searches[name] = search
    n_combinations = len(search.cv_results_["params"])
    best = search.best_index_
    print("\n" + name)
    print("Combinations:", n_combinations, " model fits:", n_combinations * 5)
    print("Best parameters:", search.best_params_)
    print("Best mean CV F1:", round(search.cv_results_["mean_test_score"][best], 3),
          " std:", round(search.cv_results_["std_test_score"][best], 3))

print("\nLogistic regression, mean CV F1 for every C:")
lr_results = searches["Logistic regression"].cv_results_
for c, score in zip(lr_results["param_model__C"], lr_results["mean_test_score"]):
    print("  C =", c, ":", round(score, 3))

# ============ task 6: threshold by cost on the validation set ============
print("\n--- Task 6: choose the threshold on the validation set ---")
thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10 ... 0.90


def cost_of(y_true, flagged):
    missed = int(((y_true == 1) & (flagged == 0)).sum())
    needless = int(((y_true == 0) & (flagged == 1)).sum())
    return MISS_COST * missed + OFFER_COST * needless


best_threshold = {}
val_cost = {}
for name, search in searches.items():
    probs = search.best_estimator_.predict_proba(X_val)[:, 1]
    print("\n" + name + ": validation cost per threshold")
    best_t = None
    best_c = None
    for t in thresholds:
        flagged = (probs >= t).astype(int)
        c = cost_of(y_val, flagged)
        print("  threshold", t, ": INR", c)
        if best_c is None or c < best_c:
            best_c = c
            best_t = t
    best_threshold[name] = best_t
    val_cost[name] = best_c
    print("Cheapest threshold:", best_t, " validation cost INR", best_c)

# ---- choose the model using VALIDATION cost only (before looking at test) ----
chosen = min(val_cost, key=val_cost.get)
print("\nSelected model (cheapest on validation):", chosen)

# ---- only now the test set is used (once per model) ----
print("\n--- Test set (used once, with the thresholds chosen above) ---")
n_test_churn = int(y_test.sum())
no_action = MISS_COST * n_test_churn
offer_all = OFFER_COST * int((y_test == 0).sum())
print("No action cost: INR", no_action)
print("Offer everybody cost: INR", offer_all)

test_results = {}
for name, search in searches.items():
    probs = search.best_estimator_.predict_proba(X_test)[:, 1]
    flagged = (probs >= best_threshold[name]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, flagged).ravel()
    cost = MISS_COST * fn + OFFER_COST * fp
    test_results[name] = {"cost": cost, "recall": recall_score(y_test, flagged),
                          "f1": f1_score(y_test, flagged)}
    print("\n" + name, "(threshold", best_threshold[name], ")")
    print("  TN", tn, " FP", fp, " FN", fn, " TP", tp)
    print("  precision", round(precision_score(y_test, flagged), 3),
          " recall", round(recall_score(y_test, flagged), 3),
          " F1", round(f1_score(y_test, flagged), 3))
    print("  total cost INR", cost, "(", round(cost / no_action * 100, 1), "% of no action )")

res = test_results[chosen]
print("Bars on test: cost <=", 0.6 * no_action, "->", res["cost"] <= 0.6 * no_action,
      "| recall >= 0.55 ->", res["recall"] >= 0.55,
      "| F1 >= 0.50 ->", res["f1"] >= 0.50)

# ============ task 7: explain, persist, score ============
print("\n--- Task 7a: explain ---")
rf_best = searches["Random forest"].best_estimator_
names = rf_best.named_steps["pre"].get_feature_names_out()
importance = pd.Series(rf_best.named_steps["model"].feature_importances_, index=names)
print("Top 5 random forest features:")
print(importance.sort_values(ascending=False).head(5).round(3))

lr_best = searches["Logistic regression"].best_estimator_
lr_names = lr_best.named_steps["pre"].get_feature_names_out()
coef = pd.Series(lr_best.named_steps["model"].coef_[0], index=lr_names)
print("\nLogistic regression coefficients:")
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
          "num__recency_days", "num__n_success_6m"]:
    print(" ", f, round(coef[f], 3))

print("\n--- Task 7b: save and reload ---")
os.makedirs("outputs", exist_ok=True)
selected = searches[chosen].best_estimator_
threshold = best_threshold[chosen]
joblib.dump(selected, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
original_probs = selected.predict_proba(X_test)[:, 1]
reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
original_pred = (original_probs >= threshold).astype(int)
reloaded_pred = (reloaded_probs >= threshold).astype(int)
print("Probabilities identical:", bool(np.array_equal(original_probs, reloaded_probs)))
print("Predictions identical:", bool(np.array_equal(original_pred, reloaded_pred)))

print("\n--- Task 7c: test scores file ---")
scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"].values,
    "churn_probability": reloaded_probs,
    "churned": y_test.values,
})
scores.to_csv("outputs/test_scores.csv", index=False)
print("Rows written:", len(scores), " columns:", list(scores.columns))
