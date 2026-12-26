"""Model training, evaluation, saving and loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.preprocess import build_preprocessor, split_features

# With fewer, the test set or a cross-validation fold may hold no fraud at all.
MIN_PER_CLASS = 20


@dataclass
class Evaluation:
    """Results on transactions the model did not see during training."""

    precision: float
    recall: float
    pr_auc: float
    amount_only_pr_auc: float  # baseline: rank by amount, no model
    fraud_rate: float  # PR-AUC of random guessing
    confusion: np.ndarray  # rows: actual, columns: predicted
    y_true: pd.Series
    scores: np.ndarray
    amounts: pd.Series


def build_model(model_type: str = "logistic", random_state: int = 42) -> TunedThresholdClassifierCV:
    """Build a classifier whose fraud cutoff is tuned for F1 on the training data only."""
    if model_type == "tree":
        classifier = DecisionTreeClassifier(min_samples_leaf=20, random_state=random_state)
    elif model_type == "logistic":
        classifier = LogisticRegression(max_iter=1000)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    pipeline = Pipeline([("preprocessor", build_preprocessor()), ("classifier", classifier)])
    return TunedThresholdClassifierCV(pipeline, scoring="f1", cv=5, random_state=random_state)


def train_and_evaluate(
    df: pd.DataFrame, model_type: str = "logistic", test_size: float = 0.25, random_state: int = 42
) -> tuple[TunedThresholdClassifierCV, Evaluation]:
    """Train on one part of the data and evaluate on the rest."""
    X, y = split_features(df)
    smallest = min((y == 0).sum(), (y == 1).sum())
    if smallest < MIN_PER_CLASS:
        raise ValueError(
            f"Need at least {MIN_PER_CLASS} fraudulent and {MIN_PER_CLASS} legitimate rows, found {smallest} of one"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    model = build_model(model_type, random_state).fit(X_train, y_train)

    predicted = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    amounts = X_test["amount"].fillna(0)
    return model, Evaluation(
        precision=precision_score(y_test, predicted, zero_division=0),
        recall=recall_score(y_test, predicted),
        pr_auc=average_precision_score(y_test, scores),
        amount_only_pr_auc=average_precision_score(y_test, amounts),
        fraud_rate=float(y_test.mean()),
        confusion=confusion_matrix(y_test, predicted),
        y_true=y_test,
        scores=scores,
        amounts=amounts,
    )


def known_types(model: TunedThresholdClassifierCV) -> list[str]:
    """Transaction types the model saw during training."""
    encoder = model.estimator_.named_steps["preprocessor"].named_transformers_["categorical"].named_steps["onehot"]
    return [t for t in encoder.categories_[0] if t != "missing"]


def save_model(model: TunedThresholdClassifierCV, path: str) -> None:
    """Save the trained model to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> TunedThresholdClassifierCV:
    """Load a saved model. Only open files you trust: joblib files can run code."""
    return joblib.load(path)
