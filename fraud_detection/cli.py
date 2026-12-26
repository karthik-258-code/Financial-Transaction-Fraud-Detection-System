"""Prompts for entering a transaction."""

from __future__ import annotations

import math

LABELS = {
    "amount": "Amount",
    "oldbalanceOrg": "Origin balance before",
    "newbalanceOrig": "Origin balance after",
    "oldbalanceDest": "Destination balance before",
    "newbalanceDest": "Destination balance after",
}


def parse_money(text: str) -> float:
    """Read an amount such as ``5000`` or ``5,000.50``."""
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        raise ValueError("Enter a number, such as 5000") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("Enter zero or a positive number")
    return value


def ask_money(label: str) -> float:
    while True:
        try:
            return parse_money(input(f"{label}: ").strip())
        except ValueError as error:
            print(f"  {error}")


def ask_type(types: list[str]) -> str:
    while True:
        value = input(f"Transaction type ({'/'.join(types)}): ").strip().upper()
        if value in types:
            return value
        print(f"  Choose one of: {', '.join(types)}")


def prompt_transaction(types: list[str]) -> dict[str, str | float]:
    """Ask for one transaction, repeating a question until its answer is valid."""
    print("Enter transaction details:")
    record: dict[str, str | float] = {
        "transaction_id": input("Transaction ID (optional): ").strip() or "manual",
        "transaction_type": ask_type(types),
    }
    for field, label in LABELS.items():
        record[field] = ask_money(label)
    return record
