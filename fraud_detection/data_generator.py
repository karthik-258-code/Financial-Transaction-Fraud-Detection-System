"""Synthetic transactions with a few known fraud patterns.

The patterns are invented for learning. They are not measured from real fraud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# How a fraudulent transaction behaves, and how often.
FRAUD_PATTERNS = {
    "takeover": 0.55,  # empties a large account
    "missing_credit": 0.25,  # money leaves, but never reaches the destination balance
    "stealth": 0.20,  # looks like a normal transaction, so it should be missed
}


def generate_transactions(rows: int = 10_000, fraud_rate: float = 0.03, seed: int = 42) -> pd.DataFrame:
    """Create ``rows`` transactions. The same arguments always give the same data."""
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1")
    if rows < 1:
        raise ValueError("rows must be at least 1")

    rng = np.random.default_rng(seed)
    is_fraud = rng.random(rows) < fraud_rate
    pattern = np.where(
        is_fraud, rng.choice(list(FRAUD_PATTERNS), size=rows, p=list(FRAUD_PATTERNS.values())), "normal"
    )
    takeover = pattern == "takeover"

    kind = np.where(
        is_fraud,
        rng.choice(["TRANSFER", "CASH_OUT"], size=rows),
        rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT"], size=rows, p=[0.5, 0.25, 0.25]),
    )

    old_origin = rng.lognormal(mean=9, sigma=1.2, size=rows) * np.where(takeover, 3, 1)
    share = rng.beta(1.2, 6, size=rows)
    # Honest customers sometimes empty an account too. Both kinds take either everything or
    # nearly everything, so the exact share taken cannot give the label away.
    drained = np.where(rng.random(rows) < 0.5, 1.0, rng.uniform(0.9, 1.0, size=rows))
    share = np.where(takeover | (~is_fraud & (rng.random(rows) < 0.01)), drained, share)

    old_origin = old_origin.round(2)
    amount = np.maximum((old_origin * share).round(2), 0.01)
    old_dest = rng.lognormal(mean=9, sigma=1.5, size=rows).round(2)
    # Some honest credits are still pending when the record is written.
    not_credited = (pattern == "missing_credit") | (~is_fraud & (rng.random(rows) < 0.03))

    return pd.DataFrame(
        {
            "transaction_id": np.arange(1, rows + 1),
            "amount": amount,
            "transaction_type": kind,
            "oldbalanceOrg": old_origin,
            "newbalanceOrig": np.maximum(old_origin - amount, 0).round(2),
            "oldbalanceDest": old_dest,
            "newbalanceDest": np.where(not_credited, old_dest, old_dest + amount).round(2),
            "isFraud": is_fraud.astype(int),
        }
    )
