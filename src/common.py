# Part B shared code: build the modelling table, split it, make the preprocessor
# Every Part B script imports this file so they all use the same data and split

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# the shared feature code lives in features.py in the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import AS_OF, NUMERIC, CATEGORICAL, add_recharge_features

LEAKY_NUMERIC = ["next_cycle_recharge_inr"]
LEAKY_CATEGORICAL = ["closure_request_logged"]


def build_table():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    return add_recharge_features(subs, rech)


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
