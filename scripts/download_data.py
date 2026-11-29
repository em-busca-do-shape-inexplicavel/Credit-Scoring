"""Download UCI dataset 350 and record provenance without overwriting data."""

import hashlib
import json
from pathlib import Path

from ucimlrepo import fetch_ucirepo


def main():
    destination = Path(__file__).resolve().parents[1] / "data/raw"
    output = destination / "credit.csv"
    if output.exists():
        raise FileExistsError(f"Preserve existing data: {output}")
    dataset = fetch_ucirepo(id=350)
    frame = dataset.data.original
    if len(frame) < 5000:
        raise ValueError("Assignment requires at least 5,000 samples.")
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    provenance = {
        "source": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "dataset_id": 350,
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
