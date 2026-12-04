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
TODO

## Part C
TODO

## Part D
TODO

## Limitations and Next Steps
TODO