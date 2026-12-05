# Tata Play Subscriber Retention & Support Copilot

## Overview
TODO

## Reproduce
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python generate_data.py`
4. `python src/audit.py`
5. `python src/clean.py`
6. `python src/build_db.py`
7. `python src/run_queries.py`
8. `python src/b1_split_leakage_preprocess.py`
9. `python src/b2_baseline_models.py`
10. `python src/b3_tune_threshold_deploy.py`
11. `python src/c1_clusters.py`
12. `python src/c2_spend_revenue.py`


## Part A

### A2. Audit of the raw tables
Script: `src/audit.py`. Run it with `python src/audit.py`.

**subscribers.csv** - shape (2415, 17): 2,415 rows, 17 columns

| Column | Data type | Missing count | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv** - shape (13055, 6): 13,055 rows, 6 columns

| Column | Data type | Missing count | Missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

**Audit figures** (all match the reference values)

| Table | Check | Result |
|---|---|---|
| subscribers | Rows | 2,415 |
| subscribers | Exact duplicate rows | 15 |
| subscribers | Distinct subscriber_id | 2,400 |
| subscribers | Blank age | 99 |
| subscribers | Age outside 10-100 | 6 |
| subscribers | Blank payment_mode | 116 |
| subscribers | Distinct raw city spellings | 22 |
| subscribers | Distinct raw auto_renew spellings | 6 |
| subscribers | Blank next_cycle_recharge_inr | 516 |
| recharges | Rows | 13,055 |
| recharges | Exact duplicate rows | 60 |
| recharges | Distinct recharge_id | 12,995 |
| recharges | amount_inr values that are not plain numbers | 366 |
| recharges | Distinct raw status spellings | 6 |
| recharges | Rows whose subscriber_id is not in subscribers.csv | 10 |

### A3. Clean subscribers
Script: `src/clean.py`. Output: `data/clean/subscribers.csv`.

| Rule | Changed |
|---|---|
| Remove exact duplicate rows | 15 rows removed (2,400 remain) |
| city: trim spaces, ignore case, Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad | 892 values changed (382 of them were one of the six names) |
| auto_renew: yes / Yes / Y to Yes, no / No / N to No | 695 values changed |
| age outside 10-100 set to missing | 6 values |

| Check | Result |
|---|---|
| city | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355, Yes 1,045 |
| Missing age remaining | 104 |
| Missing payment_mode remaining | 114 |
| Churned subscribers | 514 (21.42%) |

### A4. Clean recharges
Script: `src/clean.py`. Output: `data/clean/recharges.csv`. `data/clean/plans.csv` is plans.csv copied unchanged.

| Rule | Changed |
|---|---|
| Remove exact duplicate rows | 60 rows removed (12,995 remain) |
| Remove rows whose subscriber_id is not in the clean subscribers | 10 rows removed (12,985 remain) |
| status: lower-case | 5,099 values changed |
| amount_inr: convert to numbers; text such as INR 498 rebuilt as that subscriber's monthly_recharge_inr | 364 values rebuilt (2 of the 366 raw text amounts were in rows removed above) |
| recharge_date: parsed as a date | all 12,985 rows |

| Check | Result |
|---|---|
| status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

No missing value was filled in Part A. Imputation is done inside the Part B pipeline, after the train/test split, so that no test row can influence it. The 6 out-of-range ages were turned into missing values, not replaced.

### A5. Store and query
Scripts: `src/build_db.py` (writes `data/tataplay.db` with tables subscribers 2,400 rows, recharges 12,985 rows, plans 6 rows) and `src/run_queries.py` (runs the four queries in `sql/queries.sql`). Only successful recharges are used.

**Q1 - revenue by plan**

| plan_name | SUM(amount_inr) | AVG(amount_inr) | Subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas groupby check for Premium: sum 1,471,199, mean 860.35, 339 distinct subscribers (same as SQL).

**Q2 - subscribers who never successfully recharged:** 76 subscribers, 68 of them with tenure_months = 0.

An INNER JOIN keeps only subscribers that have a matching successful recharge, so these 76 would be dropped from the result without any warning. The LEFT JOIN keeps them with an empty recharge key, which is how they are found.

**Q3 - ranking within a city**

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total | RANK() | DENSE_RANK() | ROW_NUMBER() |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use ROW_NUMBER(), because it gives exactly one subscriber per city, while RANK() and DENSE_RANK() return every tied subscriber (for example 10 in Bengaluru).

**Q4 - running total for TP00010**

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

Scripts: `src/common.py` (shared table, split and preprocessor), `src/b1_split_leakage_preprocess.py`, `src/b2_baseline_models.py`, `src/b3_tune_threshold_deploy.py`. All use the clean tables from Part A. Run them from the project root.

### B1. Frame the problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers get a retention offer before the April 2026 cycle |
| Who acts and what do they do differently? | The retention desk contacts the flagged subscribers with a retention deal; unflagged subscribers are left alone |
| Exact target column | `churned` |
| Number, category or absent? | Category (two classes: 1 = leaves, 0 = stays) |
| What does a wrong prediction cost? | Missing a subscriber who then leaves (false negative): INR 1,200. Offering a deal to a subscriber who would have stayed (false positive): INR 300 |

Class balance: 514 churners of 2,400 subscribers (21.42%).

### B2. Modelling table, split and leakage
Script: `src/b1_split_leakage_preprocess.py`.

Recharge features are computed from the clean recharges up to 2026-03-31. Subscribers with no recharge rows get 0 for both counts. recency_days is missing for 76 subscribers (no successful recharge). There are 12 numeric and 4 categorical features.

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Split: test set first (`test_size=0.2, stratify=y, random_state=42`), then the rest into train and validation (`test_size=0.25, stratify, random_state=42`).

The training set is for fitting the preprocessing and the models; the validation set is for comparing models and choosing the threshold; the test set is used once, at the very end, to report the final score of the chosen models and may not be used for any choice.

**Leakage.** `closure_request_logged` and `next_cycle_recharge_inr` would not exist at prediction time, so they are not features in any model. Experiment (RandomForestClassifier, 100 trees, `random_state=42`, validation set, blanks left for the median imputer):

| Features | Accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.509 |

The leaky score is not a model you could ship because those two columns are only known after the subscriber has already decided to leave (or stay), so they hand the answer to the model. At prediction time they are not available. Without the two leaky columns, this forest scored 0.509 F1 on the validation set.

### B3. Preprocessing
One `ColumnTransformer`: numeric columns get median imputation then standard scaling; categorical columns get most-frequent imputation then one-hot encoding (`handle_unknown="ignore"`). It is fitted on the training rows only, and every model is a `Pipeline` that contains it.

| Item | Value |
|---|---|
| Output columns | 31 |
| Median age learned by the imputer | 38.0 |
| Mean tenure_months learned by the scaler (train) | 22.65 |
| Mean tenure_months in the full data | 22.46 |
| Missing values after the transform (train, validation) | 0, 0 |

The two means differ because the scaler only saw the 1,440 training rows, while the full-data mean also includes the validation and test rows.

### B4. Baseline, simple models and overfitting
Script: `src/b2_baseline_models.py`. All figures are on the validation set.

| Model | Accuracy | Precision | Recall | F1 (churn) | Train accuracy |
|---|---|---|---|---|---|
| Majority class (always stays) | 0.785 | - | - | 0.000 | - |
| Logistic regression (`max_iter=1000`) | 0.833 | 0.646 | 0.495 | 0.560 | - |
| Decision tree, no limit | - | - | - | 0.459 | 1.000 |
| Random forest, 100 trees | - | - | - | 0.509 | 1.000 |

Decision tree `max_depth` sweep:

| max_depth | Train accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.502 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.461 |
| 10 | 0.957 | 0.440 |

Validation F1 is best at depth 6 (0.545). The widening gap (training accuracy keeps rising while validation F1 falls from 0.545 to 0.440) shows that deeper trees are memorising the training rows, not learning patterns that carry over to new subscribers. A greedy tree picks the best split at each node with no view of future data and keeps splitting until the leaves are pure, so it ends up fitting noise.

### B5. Tune with cross-validation
Script: `src/b3_tune_threshold_deploy.py`. `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| | Logistic regression | Random forest |
|---|---|---|
| Grid | C in {0.01, 0.1, 1, 10, 100} | n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} |
| Combinations | 5 | 45 |
| Model fits (x 5 folds) | 25 | 225 |
| Best parameters | C = 100 | max_depth = 8, max_features = 5, n_estimators = 100 |
| Best mean CV F1 | 0.507 | 0.434 |
| Std of CV F1 | 0.035 | 0.060 |

Logistic regression mean CV F1 by C: 0.01 gives 0.415; 0.1 gives 0.500; 1 gives 0.503; 10 gives 0.505; 100 gives 0.507.

Logistic regression is more consistent across folds (std 0.035 against 0.060). This matters because a model whose score swings from fold to fold gives a less reliable estimate of how it will do on new subscribers.

### B6. Alert threshold by cost, then the test set
Cost of a threshold = 1,200 x missed churners + 300 x needless offers. Thresholds 0.10 to 0.90 in steps of 0.05, tried on the validation set only.

| Threshold | Logistic regression (INR) | Random forest (INR) |
|---|---|---|
| 0.10 | 65,400 | 75,000 |
| 0.15 | 61,200 | 63,900 |
| 0.20 | **56,400** | 55,800 |
| 0.25 | 60,600 | 56,400 |
| 0.30 | 61,500 | **51,900** |
| 0.35 | 62,400 | 57,300 |
| 0.40 | 63,900 | 57,900 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 88,500 |
| 0.60 | 79,500 | 102,000 |
| 0.65 | 80,400 | 105,900 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 117,600 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

Chosen thresholds (cheapest on validation): logistic regression 0.20 (INR 56,400), random forest 0.30 (INR 51,900).

Test set, used once with those thresholds (103 churners among 480):

| Policy | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | % of no action |
|---|---|---|---|---|---|---|---|---|---|
| No action | - | - | 103 | 0 | - | 0 | - | 123,600 | 100% |
| Offer everybody | 0 | 377 | 0 | 103 | - | 1 | - | 113,100 | 91.5% |
| Random forest, 0.30 | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | 54,600 | 44.2% |
| Logistic regression, 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |

**Selected model: random forest.** It was chosen on the validation cost (INR 51,900 against 56,400 for logistic regression), not on the test result. It also sends fewer needless offers (66 against 102 on the test set), which keeps the desk's workload down. Logistic regression is easier to explain, since each coefficient has a direction the retention desk can read, while the forest only offers importance rankings. The forest gives up some of that clarity, but the importances in B7 are enough to tell the desk what drives the alerts, and the validation cost favours it. On the test set the selected model costs INR 54,600 (44.2% of the no-action cost, bar 60% = INR 74,160), recall 0.718 (bar 0.55) and F1 0.609 (bar 0.50), so all three bars are met.

### B7. Explain, save and score

Top five random forest features:

| Feature | Importance | Business reading |
|---|---|---|
| support_calls_90d | 0.198 | Support-call count was the forest's most important feature. In logistic regression, more calls were associated with higher churn risk |
| recency_days | 0.090 | Days since the last successful recharge was the forest's second most important feature |
| tenure_months | 0.082 | How long the subscriber has been with Tata Play |
| n_success_6m | 0.079 | The number of successful recharges in the six-month period |
| hd_hours_per_week | 0.067 | How much the subscriber uses the HD service |

Logistic regression coefficients (on scaled features):

| Feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.075 | More support calls, higher churn risk |
| tenure_months | -0.511 | Longer tenure, lower churn risk |
| n_failed_6m | +0.211 | With the other features held constant, the model predicted higher churn risk for subscribers with more failed recharges |
| recency_days | +0.273 | Longer since the last successful recharge, higher churn risk |
| n_success_6m | -0.218 | More successful recharges, lower churn risk |

Saved model: `outputs/churn_model.joblib` (the selected random forest pipeline). After `joblib.load` it gives identical test probabilities and predictions to the original. Test scores: `outputs/test_scores.csv`, 480 rows, columns `subscriber_id`, `churn_probability`, `churned`.

**No test rows were used for fitting or choosing.** No imputer, scaler, encoder or threshold search saw test rows. Order in which the sets were used:

| Step | Data used |
|---|---|
| 1. Fit the preprocessor and models | Training rows |
| 2. Cross-validation and grid search | Training rows only (inside the 5 folds) |
| 3. Threshold search and model selection | Validation rows |
| 4. Final evaluation, saved model, test scores | Test rows, once, after steps 1 to 3 |

## Part C

Scripts: `src/c1_clusters.py` (tasks C1 and C2) and `src/c2_spend_revenue.py` (tasks C3 and C4). Part C reads `data/clean/subscribers.csv` and `outputs/test_scores.csv`.

### C1. K-means clustering
Features: `tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr` for all 2,400 subscribers, standardised with `StandardScaler`. `KMeans(n_clusters=K, n_init=10, random_state=42)` for K = 2 to 8.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

I chose K=4. Inertia kept falling, but each extra cluster gave a smaller improvement. K=3, 4 and 5 had similar silhouette scores, and the four groups at K=4 were easy to describe.

K=8 has lower inertia than K=2 because every extra centroid can only move points closer to their centroid, so inertia always falls as K grows and the lowest inertia would always point to the largest K. K=2 has the best silhouette here because the data splits into two broad groups that separate cleanly, but two segments are too coarse to act on. Neither number alone picks K: inertia always rewards more clusters, and silhouette alone would give a segmentation too coarse to use.

### C2. Profile, name and assign
The churn label is used only to describe the segments, not to build them. Cluster numbers are only labels with no order.

| segment_id | Name | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge (INR) | Churn rate |
|---|---|---|---|---|---|---|
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.8% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.6% |
| 1 | Loyal Mid-Tier | 543 | 34.16 | 22.24 | 559.73 | 13.4% |
| 0 | Light Basic | 593 | 23.58 | 7.08 | 301.33 | 22.4% |

Premium is the segment with the highest mean monthly recharge, and At-Risk is the one with the highest churn rate. Recommended actions:

| Segment | Recommended action |
|---|---|
| At-Risk | Contact early with an onboarding call and a retention offer, since these are new subscribers (about 6 months) with the highest churn |
| Premium | Protect the revenue: priority service and a loyalty reward before renewal |
| Loyal Mid-Tier | Offer an upgrade to a bigger plan or add-ons, since they are long-standing and already watch a lot |
| Light Basic | Keep the cost low: remind them of content they are not using, and use only cheap retention offers |

**New subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520):

| Step | Result |
|---|---|
| Scaled with the fitted scaler | -1.206, -0.323, -0.143 |
| Distance to At-Risk (segment 3) | 0.153 |
| Distance to Light Basic (segment 0) | 1.708 |
| Distance to Loyal Mid-Tier (segment 1) | 2.094 |
| Distance to Premium (segment 2) | 3.117 |
| Nearest centroid | At-Risk |
| `kmeans.predict` | At-Risk (agrees) |

The distance is the square root of the sum of the squared differences to the centroid, computed step by step in the script. Output: `outputs/segments.csv` (2,400 rows; `subscriber_id`, `segment_id`, `segment_name`).

### C3. Collinearity and the spend model

**Correlation matrix**

| | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921. (Sports-channels, 0.891, is below the line.)

**Spend model.** Only subscribers with `churned = 0` (1,886). Target `next_cycle_recharge_inr`, seven features, `train_test_split(test_size=0.2, random_state=42)`: 1,508 train and 378 test rows. Each pipeline is `StandardScaler` then the model; alpha for Ridge and Lasso is chosen by `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows.

| Model | Best alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| LinearRegression | - | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

**Coefficients** (on standardised features)

| Feature | LinearRegression | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.902 | 269.898 | 269.600 |
| tenure_months | 0.008 | 0.008 | 0.000 |
| hours_watched_per_week | -5.194 | -5.182 | 0.000 |
| hd_hours_per_week | 33.833 | 33.826 | 30.980 |
| sports_hours_per_week | 25.160 | 25.158 | 23.867 |
| channels_watched | 0.981 | 0.981 | 0.000 |
| support_calls_90d | -1.026 | -1.026 | -0.931 |

Lasso gave zero weight to tenure, total weekly hours and channel count. Some of the viewing measures overlap. For example, subscribers who watched more hours also tended to watch more HD, so the model could still predict recharge well after dropping total hours.

**Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4); coefficient of `hours_watched_per_week` on standardised data.

| k | LinearRegression | Ridge (alpha = 30) |
|---|---|---|
| 0 | -5.731 | 13.260 |
| 1 | -1.712 | 15.554 |
| 2 | -4.839 | 13.581 |
| 3 | -7.736 | 13.024 |
| 4 | -4.733 | 13.786 |
| Population std (ddof=0) | 1.945 | 0.896 |

I fitted each model on five different samples. The weekly-hours coefficient varied less with Ridge (0.896) than with linear regression (1.945). That makes me cautious about reading too much into the coefficient from a single fit.

### C4. Revenue at risk
For the 480 test subscribers from Part B, predicted next-cycle recharge comes from the best Ridge pipeline (alpha 0.01), for every test subscriber including those who left. `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`. Output: `outputs/retention_priority.csv` (15 rows).

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.83 | 973.55 | 805.91 | Premium | 1 |
| TP02346 | 0.73 | 1,012.06 | 737.67 | Premium | 1 |
| TP02228 | 0.58 | 1,194.10 | 698.21 | Premium | 1 |
| TP00923 | 0.52 | 1,298.76 | 681.43 | Premium | 1 |
| TP00986 | 0.70 | 908.66 | 639.42 | At-Risk | 1 |
| TP00061 | 0.68 | 866.39 | 593.16 | At-Risk | 1 |
| TP00453 | 0.57 | 1,037.07 | 590.93 | At-Risk | 1 |
| TP01620 | 0.65 | 893.39 | 578.53 | At-Risk | 1 |
| TP00188 | 0.65 | 784.09 | 507.38 | Loyal Mid-Tier | 1 |
| TP01548 | 0.37 | 1,320.75 | 484.83 | Premium | 0 |
| TP02317 | 0.43 | 1,116.04 | 482.49 | Premium | 1 |
| TP01015 | 0.40 | 1,195.13 | 476.12 | Premium | 0 |
| TP00834 | 0.65 | 726.82 | 474.83 | At-Risk | 1 |
| TP02113 | 0.76 | 621.59 | 470.50 | Loyal Mid-Tier | 1 |
| TP00789 | 0.44 | 1,069.05 | 468.48 | Premium | 0 |

Sum of revenue at risk for the 15: INR 8,689.90. Of the 15, 12 actually churned (the base rate is 21%).

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D
TODO

## Limitations and Next Steps
TODO