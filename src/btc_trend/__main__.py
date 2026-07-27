"""Command-line interface for the project."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="btc_trend",
        description="Classify the next-day Bitcoin trend with an LSTM.",
    )
    parser.parse_args()


if __name__ == "__main__":
    main()
