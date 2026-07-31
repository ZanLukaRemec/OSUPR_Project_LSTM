# Bitcoin Trend Classification

This educational project uses an LSTM network to classify whether the next
daily BTC-USD return will be greater than 0.1%.

The project uses daily OHLCV percentage changes, a 30-day lookback window, and
a chronological train/validation/test split. It compares the LSTM with a
random classifier and a buy-and-hold strategy.

This is an educational experiment, not financial advice.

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
```

`download` saves the frozen BTC-USD daily dataset locally. `prepare` creates
the chronological train, validation, and test windows. `train` fits the LSTM
and saves the model and training history. `evaluate` calculates classification
and backtest results and saves the detailed predictions and figures. Generated
data and artifacts are not tracked by Git.
