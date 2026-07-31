"""Evaluate classification and backtest results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from btc_trend.data import PROCESSED_PATH
from btc_trend.model import HISTORY_PATH, MODEL_PATH, random_predictions


RESULTS_PATH = Path("artifacts/results")


def classification_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted),
        "f1": f1_score(actual, predicted),
    }


def maximum_drawdown(equity: pd.Series) -> float:
    equity = pd.concat([pd.Series([1.0]), equity], ignore_index=True)
    return float(-(equity / equity.cummax() - 1).min())


def evaluate_model(config: dict) -> None:
    with np.load(PROCESSED_PATH) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]
        dates = data["dates_test"]
        next_returns = data["returns_test"]

    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities > 0.5).astype(int)
    random = random_predictions(len(y_test), config["model"]["seed"])

    strategy_returns = predictions * next_returns
    strategy_equity = pd.Series((1 + strategy_returns).cumprod())
    buy_hold_equity = pd.Series((1 + next_returns).cumprod())

    metrics = {
        "lstm": classification_metrics(y_test, predictions),
        "random": classification_metrics(y_test, random),
        "strategy": {
            "total_return": float(strategy_equity.iloc[-1] - 1),
            "maximum_drawdown": maximum_drawdown(strategy_equity),
        },
        "buy_and_hold": {
            "total_return": float(buy_hold_equity.iloc[-1] - 1),
            "maximum_drawdown": maximum_drawdown(buy_hold_equity),
        },
    }

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    results = pd.DataFrame(
        {
            "date": dates,
            "actual": y_test,
            "probability": probabilities,
            "prediction": predictions,
            "next_return": next_returns,
            "strategy_return": strategy_returns,
            "strategy_equity": strategy_equity,
            "buy_hold_equity": buy_hold_equity,
        }
    )
    results.to_csv(RESULTS_PATH / "predictions.csv", index=False)

    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title("LSTM Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(RESULTS_PATH / "confusion_matrix.png")
    plt.close(display.figure_)

    history = pd.read_csv(HISTORY_PATH)
    history[["loss", "val_loss"]].rename(
        columns={"loss": "Training loss", "val_loss": "Validation loss"}
    ).plot()
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy")
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / "loss_curve.png")
    plt.close()

    results.set_index("date")[["strategy_equity", "buy_hold_equity"]].rename(
        columns={
            "strategy_equity": "LSTM long/cash",
            "buy_hold_equity": "Buy and hold",
        }
    ).plot(title="Test-Set Equity Curves")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.tight_layout()
    plt.savefig(RESULTS_PATH / "equity_curve.png")
    plt.close()

    print("LSTM classification")
    print(f"Accuracy:  {metrics['lstm']['accuracy']:.3f}")
    print(f"Precision: {metrics['lstm']['precision']:.3f}")
    print(f"Recall:    {metrics['lstm']['recall']:.3f}")
    print(f"F1:        {metrics['lstm']['f1']:.3f}")
    print("\nRandom classification")
    print(f"Accuracy:  {metrics['random']['accuracy']:.3f}")
    print(f"Precision: {metrics['random']['precision']:.3f}")
    print(f"Recall:    {metrics['random']['recall']:.3f}")
    print(f"F1:        {metrics['random']['f1']:.3f}")
    print("\nBacktest")
    print(f"Strategy return:           {metrics['strategy']['total_return']:.1%}")
    print(f"Strategy maximum drawdown: {metrics['strategy']['maximum_drawdown']:.1%}")
    print(f"Buy-and-hold return:       {metrics['buy_and_hold']['total_return']:.1%}")
    print(f"Buy-and-hold drawdown:     {metrics['buy_and_hold']['maximum_drawdown']:.1%}")
    print(f"Saved results to {RESULTS_PATH}")
