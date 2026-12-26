"""Data loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_transactions_csv(path: str) -> pd.DataFrame:
    """Load transactions from a CSV file.

    Expects a header row with at least the following columns:
    - transaction_id
    - amount
    - transaction_type
    - oldbalanceOrg
    - newbalanceOrig
    - oldbalanceDest
    - newbalanceDest
    - isFraud
    """

    if not Path(path).exists():
        raise FileNotFoundError(f"No dataset at {path}. Create one with: python main.py generate")
    df = pd.read_csv(path)

    # Ensure required columns exist
    required = {
        "transaction_id",
        "amount",
        "transaction_type",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    if df.empty or not df["isFraud"].isin([0, 1]).all():
        raise ValueError("isFraud must be 0 or 1 on every row, and the file cannot be empty")

    return df
