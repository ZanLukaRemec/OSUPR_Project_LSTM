# Bitcoin Trend Classification

This educational project uses an LSTM network to classify whether the next
daily BTC-USD return will be greater than 0.1%.

This is an educational experiment, not financial advice.

## Method

The dataset contains daily BTC-USD prices from 1 January 2018 through 26 July
2026. The features are percentage changes of Open, High, Low, Close, and
Volume. Each sample contains the previous 30 observations, and its target is 1
when the following daily Close return is strictly greater than 0.1%.

Samples are split chronologically into 70% training, 15% validation, and 15%
test data. The MinMaxScaler is fitted only on the training period. The model is
an LSTM with 64 units followed by one sigmoid output. It uses Adam, binary
cross-entropy, batch size 32, seed 42, and early stopping on validation loss.

Classification results are compared with a seeded random classifier. The
long/cash backtest holds Bitcoin when the model probability is greater than
0.5 and is compared with buy and hold. Transaction costs are not included.

## Setup

Python 3.12 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

## Commands

```powershell
python -m btc_trend download
python -m btc_trend prepare
python -m btc_trend train
python -m btc_trend evaluate
python -m btc_trend run-all
```

`download` saves the frozen BTC-USD daily dataset locally. `prepare` creates
the chronological train, validation, and test windows. `train` fits the LSTM
and saves the model and training history. `evaluate` calculates classification
and backtest results and saves the detailed predictions and figures. Generated
data and artifacts are not tracked by Git. `run-all` runs all four steps in
sequence.

## Local outputs

The commands create these local files:

- `data/raw/btc_usd.csv` with downloaded prices;
- `data/processed/dataset.npz` with prepared windows;
- `artifacts/model.keras` and `artifacts/history.csv` from training;
- `artifacts/results/metrics.json` and `predictions.csv` from evaluation;
- confusion matrix, loss curve, and equity curve PNG files.

## Limitations

The project uses only one asset and basic daily OHLCV data. The dataset is
small for a neural network, market behaviour changes over time, and results
from one historical test period do not guarantee future performance. The
backtest also ignores transaction costs, slippage, taxes, and interest on
cash. The results should therefore be treated as a school experiment rather
than a trading recommendation.
