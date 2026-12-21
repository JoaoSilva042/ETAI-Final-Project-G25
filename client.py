"""Client interface: prediction for ONE purchase, in the same format as test.csv.

Examples (from the project root):
    python client.py --id 12345                 # a row of test.csv
    python client.py --input data/examples/new_customer.json    # a file (csv or json) with one purchase
"""

import argparse
import json

from src.predict import predict_single_purchase


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="CSV or JSON file with one purchase (same columns as test.csv).")
    source.add_argument("--id", type=int, help="ID of a row of test.csv.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: the one in the project root).")
    args = parser.parse_args()

    try:
        result = predict_single_purchase(args.config, input_path=args.input, row_id=args.id)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
