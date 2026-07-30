"""Train the LSTM model."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from btc_trend.data import PROCESSED_PATH


MODEL_PATH = Path("artifacts/model.keras")
HISTORY_PATH = Path("artifacts/history.csv")


def random_predictions(size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, size)


def build_model(input_shape: tuple[int, int], settings: dict) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=input_shape),
            tf.keras.layers.LSTM(settings["lstm_units"]),
            tf.keras.layers.Dropout(settings["dropout"]),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(settings["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(config: dict) -> None:
    settings = config["model"]
    tf.keras.utils.set_random_seed(settings["seed"])

    with np.load(PROCESSED_PATH) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_validation = data["X_validation"]
        y_validation = data["y_validation"]

    model = build_model(X_train.shape[1:], settings)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=settings["patience"],
        restore_best_weights=True,
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=settings["max_epochs"],
        batch_size=settings["batch_size"],
        callbacks=[early_stopping],
        shuffle=False,
        verbose=2,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    pd.DataFrame(history.history).to_csv(HISTORY_PATH, index=False)

    _, validation_accuracy = model.evaluate(
        X_validation,
        y_validation,
        verbose=0,
    )
    random = random_predictions(len(y_validation), settings["seed"])
    random_accuracy = (random == y_validation).mean()
    print(f"Validation accuracy: {validation_accuracy:.3f}")
    print(f"Random validation accuracy: {random_accuracy:.3f}")
    print(f"Saved model to {MODEL_PATH}")
