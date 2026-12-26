"""Command line for the Fraud Detection System."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from fraud_detection.cli import prompt_transaction
from fraud_detection.data_generator import generate_transactions
from fraud_detection.data_loader import load_transactions_csv
from fraud_detection.database import PredictionDB
from fraud_detection.model import Evaluation, known_types, load_model, save_model, train_and_evaluate
from fraud_detection.preprocess import FEATURES
from fraud_detection.stats import dataset_statistics, print_stats
from fraud_detection.visualize import plot_amount_distribution, plot_class_balance, plot_precision_recall

DEFAULT_DATA_PATH = "data/transactions.csv"
DEFAULT_MODEL_PATH = "models/fraud_model.joblib"
DEFAULT_DB_PATH = "db/transactions.db"


def generate_command(args: argparse.Namespace) -> None:
    df = generate_transactions(rows=args.rows, fraud_rate=args.fraud_rate, seed=args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df):,} synthetic transactions to {args.output}")


def train_command(args: argparse.Namespace) -> None:
    df = load_transactions_csv(args.data)
    print_stats(dataset_statistics(df))

    model, evaluation = train_and_evaluate(df, model_type=args.model)
    print_evaluation(evaluation)
    save_model(model, args.model_path)
    print("Model saved to", args.model_path)
    if args.plot:
        plot_precision_recall(evaluation, args.plot)


def predict_command(args: argparse.Namespace) -> None:
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"No model at {args.model_path}. Create one with: python main.py train")
    model = load_model(args.model_path)
    db = PredictionDB(args.db)

    while True:
        transaction = prompt_transaction(known_types(model))
        X = pd.DataFrame([transaction])[FEATURES]
        probability = float(model.predict_proba(X)[0, 1])
        predicted = int(model.predict(X)[0])

        print(f"\n  -> {'Fraudulent' if predicted else 'Legitimate'} (fraud probability {probability:.1%})")
        db.insert({**transaction, "predicted": predicted, "probability": probability})

        if input("\nPredict another transaction? (y/n): ").strip().lower() != "y":
            break


def stats_command(args: argparse.Namespace) -> None:
    db = PredictionDB(args.db)
    total, fraud = db.counts()
    print("\n=== Saved Predictions ===")
    print(f"Transactions checked: {total}")
    print(f"Predicted fraud: {fraud}")

    for item in db.recent():
        print(
            f"  id={item['transaction_id']} type={item['transaction_type']} amount={item['amount']:,.2f} "
            f"{'FRAUD' if item['predicted'] else 'ok'} ({item['probability']:.1%})"
        )


def visualize_command(args: argparse.Namespace) -> None:
    df = load_transactions_csv(args.data)
    plot_class_balance(df, output_path=args.output)
    plot_amount_distribution(df, output_path=args.output_amount)


def print_evaluation(result: Evaluation) -> None:
    (true_legit, false_alarms), (missed, caught) = result.confusion
    print(f"=== Results on {result.confusion.sum():,} held-out transactions ===")
    print(f"Precision: {result.precision:.3f}  ({caught} of {caught + false_alarms} alerts were fraud)")
    print(f"Recall   : {result.recall:.3f}  ({caught} of {caught + missed} frauds were caught)")
    print(f"PR-AUC   : {result.pr_auc:.3f}")
    print(f"  Baseline, largest amounts first: {result.amount_only_pr_auc:.3f}")
    print(f"  Baseline, random guessing      : {result.fraud_rate:.3f}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Financial Transaction Fraud Detection System")
    commands = parser.add_subparsers(required=True)

    generate = commands.add_parser("generate", help="Create a synthetic dataset")
    generate.add_argument("--rows", type=int, default=10_000)
    generate.add_argument("--fraud-rate", type=float, default=0.03)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output", default=DEFAULT_DATA_PATH, help="Where to save the CSV")
    generate.set_defaults(run=generate_command)

    train = commands.add_parser("train", help="Train and evaluate a model")
    train.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to CSV dataset")
    train.add_argument("--model", default="logistic", choices=["logistic", "tree"], help="Model type")
    train.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Where to save the trained model")
    train.add_argument("--plot", help="Save a precision-recall chart to this path")
    train.set_defaults(run=train_command)

    predict = commands.add_parser("predict", help="Check a transaction")
    predict.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to a trained model")
    predict.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite file where predictions are saved")
    predict.set_defaults(run=predict_command)

    stats = commands.add_parser("stats", help="Show saved predictions")
    stats.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite database path")
    stats.set_defaults(run=stats_command)

    visualize = commands.add_parser("visualize", help="Chart the dataset")
    visualize.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to CSV dataset")
    visualize.add_argument("--output", help="Save the class balance chart here instead of showing it")
    visualize.add_argument("--output-amount", help="Save the amount chart here instead of showing it")
    visualize.set_defaults(run=visualize_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
