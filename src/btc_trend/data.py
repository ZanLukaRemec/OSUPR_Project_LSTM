"""Download and prepare the BTC-USD dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler


RAW_PATH = Path("data/raw/btc_usd.csv")
PROCESSED_PATH = Path("data/processed/dataset.npz")


def download_data(config: dict, force: bool = False) -> None:
    if RAW_PATH.exists() and not force:
        print(f"Using existing data: {RAW_PATH}")
        return

    settings = config["data"]
    data = yf.download(
        settings["ticker"],
        start=settings["start"],
        end=settings["end"],
        interval=settings["interval"],
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )
    if data.empty:
        raise ValueError("No data was downloaded.")

    features = settings["features"]
    missing = [column for column in features if column not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    data[features].to_csv(RAW_PATH, index_label="Date")
    print(f"Saved {len(data)} rows to {RAW_PATH}")


def make_feature_frame(
    raw: pd.DataFrame,
    features: list[str],
    threshold: float,
) -> pd.DataFrame:
    frame = raw[features].pct_change(fill_method=None)
    next_return = raw["Close"].pct_change(fill_method=None).shift(-1)
    frame["target"] = (next_return > threshold).astype(int)
    frame["next_return"] = next_return
    return frame.iloc[1:-1]


def build_dataset(
    frame: pd.DataFrame,
    features: list[str],
    lookback: int,
    train_ratio: float,
    validation_ratio: float,
) -> dict[str, np.ndarray]:
    anchors = np.arange(lookback - 1, len(frame))
    train_end = int(len(anchors) * train_ratio)
    validation_end = train_end + int(len(anchors) * validation_ratio)
    split_anchors = {
        "train": anchors[:train_end],
        "validation": anchors[train_end:validation_end],
        "test": anchors[validation_end:],
    }

    scaler = MinMaxScaler()
    last_train_row = split_anchors["train"][-1]
    scaler.fit(frame[features].iloc[: last_train_row + 1])
    scaled_features = scaler.transform(frame[features])

    dataset: dict[str, np.ndarray] = {}
    for split, indices in split_anchors.items():
        dataset[f"X_{split}"] = np.array(
            [
                scaled_features[index - lookback + 1 : index + 1]
                for index in indices
            ]
        )
        dataset[f"y_{split}"] = frame["target"].iloc[indices].to_numpy()
        dataset[f"dates_{split}"] = frame.index[indices].to_numpy()
        dataset[f"returns_{split}"] = frame["next_return"].iloc[indices].to_numpy()

    return dataset


def prepare_data(config: dict) -> None:
    settings = config["data"]
    raw = pd.read_csv(RAW_PATH, parse_dates=["Date"], index_col="Date")
    frame = make_feature_frame(
        raw,
        settings["features"],
        settings["target_threshold"],
    )
    dataset = build_dataset(
        frame,
        settings["features"],
        settings["lookback"],
        settings["train_ratio"],
        settings["validation_ratio"],
    )

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_PATH, **dataset)

    for split in ("train", "validation", "test"):
        targets = dataset[f"y_{split}"]
        positive = int(targets.sum())
        print(
            f"{split}: {len(targets)} samples "
            f"({positive} positive, {len(targets) - positive} negative)"
        )

    print(f"Saved prepared data to {PROCESSED_PATH}")
