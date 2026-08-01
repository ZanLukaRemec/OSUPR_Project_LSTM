"""Command-line interface for the project."""

import argparse
import tomllib

from btc_trend.data import download_data, prepare_data


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="btc_trend",
        description="Classify the next-day Bitcoin trend with an LSTM.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download_parser = commands.add_parser("download", help="Download BTC-USD data.")
    download_parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even if the local CSV exists.",
    )
    commands.add_parser("prepare", help="Prepare scaled time-series windows.")
    commands.add_parser("train", help="Train the LSTM model.")
    commands.add_parser("evaluate", help="Evaluate the model on the test set.")
    commands.add_parser("run-all", help="Run the complete pipeline.")
    args = parser.parse_args()

    with open("config.toml", "rb") as file:
        config = tomllib.load(file)

    if args.command == "download":
        download_data(config, args.force)
    elif args.command == "prepare":
        prepare_data(config)
    elif args.command == "train":
        from btc_trend.model import train_model

        train_model(config)
    elif args.command == "evaluate":
        from btc_trend.evaluation import evaluate_model

        evaluate_model(config)
    elif args.command == "run-all":
        download_data(config)
        prepare_data(config)

        from btc_trend.model import train_model
        from btc_trend.evaluation import evaluate_model

        train_model(config)
        evaluate_model(config)


if __name__ == "__main__":
    main()
