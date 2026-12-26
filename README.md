# Financial Transaction Fraud Detection System

A command-line tool that learns to flag fraudulent transactions with scikit-learn. It creates its own data, measures the model on transactions it has never seen, and compares it with simple baselines.

**The data is synthetic.** The fraud patterns were invented for this project, so the results show that the pipeline works, not how it would do on real payments.

## Results

Default model (logistic regression), 10,000 transactions with 2.9% fraud, tested on the 2,500 kept out of training:

| | Precision | Recall | PR-AUC |
| --- | --- | --- | --- |
| Model | 0.58 | 0.81 | 0.66 |
| Flag the largest amounts first | – | – | 0.20 |
| Random guessing | – | – | 0.03 |

It caught 59 of 73 frauds and raised 43 false alarms. Accuracy is left out on purpose: calling everything legitimate would score 97% and catch nothing.

![Precision and recall of the model against ranking by amount](docs/precision-recall.png)

Scores depend on the random data. Across ten datasets made with different seeds, PR-AUC ranged from 0.52 to 0.75. A decision tree is also available and scored slightly lower on average.

## How it works

1. **Generate.** Most transactions are ordinary. Fraud follows one of three patterns: emptying a large account (55%), money that never reaches the destination balance (25%), and fraud that looks normal (20%). Some honest transactions also empty accounts or have pending credits, so no single rule finds all fraud.
2. **Build features.** The share of the balance being moved, whether the balances before and after add up, log-scaled amounts, and the transaction type.
3. **Train and test.** 75% of the data trains the model and picks the fraud cutoff by cross-validation. The other 25% is used only for the scores above.

![Amounts for legitimate and fraudulent transactions overlap](docs/amounts.png)

## Setup

Needs Python 3.10 or newer.

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows
source .venv/bin/activate         # macOS/Linux
pip install -r requirements.txt
```

## Usage

```bash
python main.py generate                                 # create data/transactions.csv
python main.py train --plot docs/precision-recall.png   # train, evaluate, save the model
python main.py predict                                  # check a transaction
python main.py stats                                    # list saved predictions
python main.py visualize                                # chart the dataset
```

`predict` asks for the details and answers with a probability:

```
Transaction type (CASH_OUT/PAYMENT/TRANSFER): transfer
Amount: 60,000
Origin balance before: 60000
Origin balance after: 0
Destination balance before: 8000
Destination balance after: 68000

  -> Fraudulent (fraud probability 85.0%)
```

Run any command with `--help` for its options, such as `train --model tree`.

### Using your own data

Pass a CSV to `train --data`. It needs these columns: `transaction_id`, `amount`, `transaction_type`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, and `isFraud` (0 or 1), with at least 20 rows of each class.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Project structure

```
main.py                    command line
fraud_detection/
  data_generator.py        synthetic transactions
  data_loader.py           reads and checks CSV files
  preprocess.py            features
  model.py                 training, evaluation, saving
  cli.py                   prompts and input checks
  database.py              saved predictions (SQLite)
  stats.py, visualize.py   summary and charts
tests/                     automated tests
```
