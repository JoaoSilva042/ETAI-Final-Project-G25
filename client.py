"""Client interface: prediction for ONE new purchase.

Examples (from the project root):
    # customer with history
    python client.py --customer-id 103940 --date 2025-02-20 --set "Total a Pagar=450"
    # new customer (unknown or omitted ID)
    python client.py --date 2025-06-01 --set "Total a Pagar=120" "payment_type=Maybe Tomorrow Payment 10"
"""
import argparse
import json

from src.predict import predict_single_purchase


def parse_pairs(pairs: list[str]) -> dict:
    # ['Total a Pagar=450', 'payment_type=X'] -> {'Total a Pagar': 450.0, 'payment_type': 'X'}
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"Invalid format '{pair}'. Use COLUMN=VALUE.")
        key, value = pair.split("=", 1)
        try:
            out[key.strip()] = float(value)
        except ValueError:
            out[key.strip()] = value.strip()  # not a number: keep it as text (categories)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--customer-id", type=int, default=None,
                        help="Customer ID. If omitted or unknown, the customer is treated as new.")
    parser.add_argument("--date", default=None, help="Purchase date (YYYY-MM-DD). Default: today.")
    parser.add_argument("--set", nargs="*", default=[], metavar="COLUMN=VALUE",
                        help='Purchase values, for example: --set "Total a Pagar=450"')
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: the one in the project root).")
    args = parser.parse_args()

    data = parse_pairs(args.set)
    if args.customer_id is not None:
        data["customer_id"] = args.customer_id
    if args.date:
        data["purchase_date"] = args.date

    result = predict_single_purchase(data, args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()