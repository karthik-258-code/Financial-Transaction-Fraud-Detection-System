import builtins
import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from fraud_detection.cli import parse_money
from fraud_detection.data_generator import generate_transactions
from fraud_detection.data_loader import load_transactions_csv
from fraud_detection.database import PredictionDB
from fraud_detection.model import known_types, load_model, train_and_evaluate
from fraud_detection.preprocess import FEATURES, add_features
from fraud_detection.visualize import plot_amount_distribution, plot_class_balance
from main import main


@pytest.fixture(scope="session")
def data():
    return generate_transactions(rows=4000, fraud_rate=0.05, seed=1)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def answer(monkeypatch, *replies):
    replies = iter(replies)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(replies))


def test_generator_is_repeatable_and_has_requested_fraud_rate(data):
    pd.testing.assert_frame_equal(data, generate_transactions(rows=4000, fraud_rate=0.05, seed=1))
    assert not data["amount"].equals(generate_transactions(rows=4000, fraud_rate=0.05, seed=2)["amount"])
    assert data["isFraud"].mean() == pytest.approx(0.05, abs=0.015)
    assert (data[["amount", "newbalanceOrig", "newbalanceDest"]] >= 0).all().all()


def test_mismatch_feature_marks_money_that_never_arrived():
    row = dict(amount=100, oldbalanceOrg=500, newbalanceOrig=400, oldbalanceDest=50)
    features = add_features(pd.DataFrame([{**row, "newbalanceDest": 150}, {**row, "newbalanceDest": 50}]))
    assert features["dest_mismatch"].iloc[0] == 0
    assert features["dest_mismatch"].iloc[1] > 0.9


@pytest.mark.parametrize("model_type", ["tree", "logistic"])
def test_model_beats_baselines_on_held_out_rows(data, model_type):
    _, result = train_and_evaluate(data, model_type)
    assert result.confusion.sum() == len(data) * 0.25
    assert result.pr_auc > result.amount_only_pr_auc + 0.2 > result.fraud_rate + 0.2
    # Stealth fraud looks normal, so a perfect score would mean the labels leaked.
    assert result.recall < 1


def test_shuffled_labels_cannot_be_learned(data):
    shuffled = data.assign(isFraud=np.random.default_rng(0).permutation(data["isFraud"]))
    _, result = train_and_evaluate(shuffled)
    assert result.pr_auc < 0.15


def test_extra_columns_and_missing_values_are_handled(data):
    messy = data.assign(note="x")
    messy.loc[messy.index[:50], ["amount", "transaction_type"]] = None
    model, _ = train_and_evaluate(messy)
    assert known_types(model) == ["CASH_OUT", "PAYMENT", "TRANSFER"]


def test_too_little_fraud_is_refused(data):
    with pytest.raises(ValueError, match="at least 20"):
        train_and_evaluate(data[data["isFraud"] == 0].head(100))


@pytest.mark.parametrize("text,value", [("5000", 5000), ("5,000.50", 5000.5), ("0", 0)])
def test_parse_money(text, value):
    assert parse_money(text) == value


@pytest.mark.parametrize("text", ["", "abc", "-1", "nan", "inf"])
def test_parse_money_rejects(text):
    with pytest.raises(ValueError):
        parse_money(text)


def test_loader_explains_bad_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate"):
        load_transactions_csv(str(tmp_path / "none.csv"))
    path = tmp_path / "bad.csv"
    path.write_text("transaction_id,amount\n1,2\n")
    with pytest.raises(ValueError, match="isFraud"):
        load_transactions_csv(str(path))


def test_database_counts_and_orders(tmp_path):
    db = PredictionDB(str(tmp_path / "sub" / "p.db"))
    assert db.counts() == (0, 0)
    base = dict.fromkeys(FEATURES, 1.0) | {"transaction_type": "PAYMENT", "probability": 0.5}
    db.insert({**base, "transaction_id": "a", "predicted": 1})
    db.insert({**base, "transaction_id": "b", "predicted": 0})
    assert db.counts() == (2, 1)
    assert [r["transaction_id"] for r in db.recent()] == ["b", "a"]


def test_charts_work_with_one_class(data, tmp_path):
    legit = data[data["isFraud"] == 0]
    for plot in (plot_class_balance, plot_amount_distribution):
        plot(legit, str(tmp_path / "charts" / f"{plot.__name__}.png"))
    assert len(list((tmp_path / "charts").iterdir())) == 2


def test_command_line_from_start_to_finish(workdir, monkeypatch, capsys):
    assert main(["predict"]) == 1
    assert "python main.py train" in capsys.readouterr().err

    assert main(["generate", "--rows", "4000", "--fraud-rate", "0.05"]) == 0
    assert main(["train", "--model-path", "m.joblib"]) == 0  # a path without a folder
    assert "held-out" in capsys.readouterr().out

    answer(
        monkeypatch,
        "drained", "banana", "transfer", "60,000", "60000", "0", "8000", "68000", "y",
        "coffee", "PAYMENT", "oops", "200", "9000", "8800", "5000", "5200", "n",
    )
    assert main(["predict", "--model-path", "m.joblib"]) == 0
    output = capsys.readouterr().out
    assert "Choose one of" in output and "Enter a number" in output

    drained, coffee = reversed(PredictionDB().recent())
    assert (drained["amount"], drained["predicted"], coffee["predicted"]) == (60000, 1, 0)
    assert drained["probability"] > coffee["probability"]

    assert main(["stats"]) == 0
    assert "Transactions checked: 2" in capsys.readouterr().out
    assert load_model("m.joblib") is not None
