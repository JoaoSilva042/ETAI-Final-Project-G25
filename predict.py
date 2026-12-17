"""Batch prediction: writes the Kaggle submission and the regression predictions.

Usage (from the project root):
    python predict.py
    python predict.py --input other_file.csv
"""
import argparse

from src.predict import run_batch_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=None,
                        help="CSV with the same columns as test.csv (default: data.test in config.yaml).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: the one in the project root).")
    args = parser.parse_args()

    # Uses the 'full' model (artifacts.predict_variant) and never retrains
    paths = run_batch_prediction(args.config, input_csv=args.input)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()