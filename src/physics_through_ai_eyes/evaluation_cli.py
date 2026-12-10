"""Score prediction CSVs against a validation-label CSV."""
import argparse
import json
from .mra import score_csvs


def main():
    parser = argparse.ArgumentParser(description="Calculate QuantiPhy MRA on validation data.")
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--labels-csv", required=True)
    args = parser.parse_args()
    report = score_csvs(args.predictions_csv, args.labels_csv)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
