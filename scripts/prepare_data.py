"""Validate before writing; preserve existing outputs and emit aggregate evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

from credit_scoring.data import prepare_splits, validate_batch


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data/raw/credit.csv")
    parser.add_argument("--output", type=Path, default=root / "data/processed")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; existing data is preserved.")
    frame = pd.read_csv(args.input)
    parts = prepare_splits(frame)
    # Demonstrate rejection without logging customer values.
    invalid = parts["production"].head(10).copy()
    invalid.loc[0, "X5"] = -1
    invalid.loc[1, "X1"] = -100
    invalid.loc[2, "ID"] = invalid.loc[3, "ID"]
    try:
        validate_batch(invalid)
    except SchemaErrors as error:
        rejection = {
            "status": "blocked", "failure_count": len(error.failure_cases),
            "columns": sorted(error.failure_cases.column.dropna().unique().tolist()),
        }
    else:
        raise AssertionError("Invalid batch was not blocked")
    args.output.mkdir(parents=True)
    summary = {
        "seed": 42,
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "invalid_batch": rejection,
        "splits": {},
    }
    for name, part in parts.items():
        if name == "production":
            part[["ID", "Y"]].to_csv(args.output / "production_labels.csv", index=False)
            part.drop(columns="Y").to_csv(args.output / "production.csv", index=False)
        else:
            part.to_csv(args.output / f"{name}.csv", index=False)
        summary["splits"][name] = {"rows": len(part), "default_rate": float(part.Y.mean())}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
