# Part C tasks 3 and 4: collinearity, spend model (Linear, Ridge, Lasso), revenue at risk

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

pd.set_option("display.width", 200)

subs = pd.read_csv("data/clean/subscribers.csv")

# ---------- task 3a: correlation ----------
print("--- Correlation matrix ---")
corr_cols = ["hours_watched_per_week", "hd_hours_per_week",
             "sports_hours_per_week", "channels_watched"]
corr = subs[corr_cols].corr()
print(corr.round(3))

print("\nPairs with absolute correlation above 0.9:")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        value = corr.iloc[i, j]
        if abs(value) > 0.9:
            print(" ", corr_cols[i], "-", corr_cols[j], ":", round(value, 3))

# ---------- task 3b: spend model on subscribers who stayed ----------
features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
            "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
            "support_calls_90d"]
stayed = subs[subs["churned"] == 0]
X = stayed[features]
y = stayed["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\n--- Spend model ---")
print("Train rows:", len(X_train), " Test rows:", len(X_test))

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

linear_pipe = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
ridge_pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
lasso_pipe = Pipeline([("scale", StandardScaler()), ("model", Lasso(max_iter=10000))])

# linear regression has nothing to tune, so just cross-validate it
linear_pipe.fit(X_train, y_train)
linear_cv = cross_val_score(linear_pipe, X_train, y_train, cv=5, scoring="r2").mean()

ridge_search = GridSearchCV(ridge_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
ridge_search.fit(X_train, y_train)

lasso_search = GridSearchCV(lasso_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
lasso_search.fit(X_train, y_train)

results = []
models = [
    ("LinearRegression", linear_pipe, "-", linear_cv),
    ("Ridge", ridge_search.best_estimator_, ridge_search.best_params_["model__alpha"], ridge_search.best_score_),
    ("Lasso", lasso_search.best_estimator_, lasso_search.best_params_["model__alpha"], lasso_search.best_score_),
]
for name, model, alpha, cv_r2 in models:
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    results.append([name, alpha, round(cv_r2, 4), round(r2, 4), round(mae, 2), round(rmse, 2)])
print(pd.DataFrame(results, columns=["model", "best_alpha", "cv_R2", "test_R2", "test_MAE", "test_RMSE"]).to_string(index=False))

# ---------- task 3c: which coefficients did Lasso set to zero ----------
print("\n--- Coefficients (on standardised features) ---")
coef_table = pd.DataFrame({
    "LinearRegression": linear_pipe.named_steps["model"].coef_,
    "Ridge": ridge_search.best_estimator_.named_steps["model"].coef_,
    "Lasso": lasso_search.best_estimator_.named_steps["model"].coef_,
}, index=features)
print(coef_table.round(3))
lasso_coef = lasso_search.best_estimator_.named_steps["model"].coef_
zero_features = []
for feature, coefficient in zip(features, lasso_coef):
    if coefficient == 0:
        zero_features.append(feature)
print("\nLasso coefficients that are exactly zero:", zero_features)

# ---------- task 3d: stability experiment ----------
print("\n--- Stability of the hours_watched_per_week coefficient ---")
hours_position = features.index("hours_watched_per_week")
linear_coefs = []
ridge_coefs = []
for k in range(5):
    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    lin = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    lin.fit(sample_X, sample_y)
    linear_coefs.append(lin.named_steps["model"].coef_[hours_position])

    rid = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=30))])
    rid.fit(sample_X, sample_y)
    ridge_coefs.append(rid.named_steps["model"].coef_[hours_position])

print("LinearRegression coefficients:", np.round(linear_coefs, 3))
print("Ridge(alpha=30) coefficients:", np.round(ridge_coefs, 3))
print("Population std (ddof=0), LinearRegression:", round(np.std(linear_coefs), 3))
print("Population std (ddof=0), Ridge:", round(np.std(ridge_coefs), 3))

# ---------- task 4: revenue at risk on the 480 test subscribers ----------
print("\n--- Revenue at risk ---")
scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

test_subs = subs[subs["subscriber_id"].isin(scores["subscriber_id"])]
best_ridge = ridge_search.best_estimator_
predicted_next = best_ridge.predict(test_subs[features])
predicted_table = pd.DataFrame({
    "subscriber_id": test_subs["subscriber_id"].values,
    "predicted_next_recharge_inr": predicted_next,
})

risk = scores.merge(predicted_table, on="subscriber_id")
risk = risk.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id")
risk["revenue_at_risk_inr"] = risk["churn_probability"] * risk["predicted_next_recharge_inr"]
print("Test subscribers scored:", len(risk))

top15 = risk.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top15 = top15[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "revenue_at_risk_inr", "segment_name", "churned"]]
top15.to_csv("outputs/retention_priority.csv", index=False)

print(top15.round(2).to_string(index=False))
print("\nSum of revenue at risk for the 15:", round(top15["revenue_at_risk_inr"].sum(), 2))
print("How many of the 15 actually churned:", int(top15["churned"].sum()))
