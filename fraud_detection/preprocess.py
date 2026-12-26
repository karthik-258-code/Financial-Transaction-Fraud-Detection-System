"""Feature preparation, saved inside the model so training and prediction always match."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "isFraud"
CATEGORICAL = ["transaction_type"]
MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
FEATURES = CATEGORICAL + MONEY


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw balances into signals that mean the same for small and large accounts."""
    amount = df["amount"]
    scale = amount.abs() + 1
    features = pd.DataFrame(
        {
            "share_of_balance": (amount / (df["oldbalanceOrg"].abs() + 1)).clip(0, 2),
            "origin_mismatch": ((df["oldbalanceOrg"] - amount - df["newbalanceOrig"]).abs() / scale).clip(0, 2),
            "dest_mismatch": ((df["oldbalanceDest"] + amount - df["newbalanceDest"]).abs() / scale).clip(0, 2),
        },
        index=df.index,
    )
    for column in MONEY:
        features[f"log_{column}"] = np.log1p(df[column].clip(lower=0))
    return features


def build_preprocessor() -> ColumnTransformer:
    """Median-fill and scale numbers; one-hot encode the transaction type."""
    numeric = Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer([("numeric", numeric, MONEY), ("categorical", categorical, CATEGORICAL)])


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model's input columns and the fraud label. Extra columns are ignored."""
    return df[FEATURES], df[TARGET].astype(int)
