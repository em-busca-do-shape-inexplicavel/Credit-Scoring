"""Generate local HTML/JSON evidence with a frozen model; no cloud upload."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from pandera.errors import SchemaErrors

from credit_scoring.data import validate_batch
from credit_scoring.drift import numerical_drift, scenarios
from credit_scoring.model import CATEGORICAL, NUMERIC, evaluate


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ["DO_NOT_TRACK"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "reports/drift")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory to preserve evidence")
    data_dir = root / "data/processed"
    reference = validate_batch(pd.read_csv(data_dir / "reference.csv"))
    inputs = validate_batch(pd.read_csv(data_dir / "production.csv"), labeled=False)
    labels = pd.read_csv(data_dir / "production_labels.csv")
    if set(inputs.ID) != set(labels.ID) or set(inputs.ID) & set(reference.ID):
        raise ValueError("Production label mismatch or reference overlap")
    production = validate_batch(inputs.merge(labels, on="ID", validate="one_to_one"))
    model_path = root / "models/baseline.joblib"
    artifact = joblib.load(model_path)
    model, threshold = artifact["pipeline"], artifact["threshold"]
    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    columns = NUMERIC + CATEGORICAL
    ref = Dataset.from_pandas(reference[columns], data_definition=definition)
    args.output.mkdir(parents=True)
    summary = {
        "versions": {p: version(p) for p in ["pandas", "evidently", "scikit-learn", "scipy"]},
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "threshold": threshold,
        "policy": "Numeric KS p<0.05/14 and D>=0.1; F1 drop >0.05 versus same-cohort control",
        "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [data_dir / "reference.csv", data_dir / "production.csv",
                                    data_dir / "production_labels.csv"]},
        "scenarios": {},
    }
    control_f1 = None
    for name, batch in scenarios(production).items():
        try:
            validate_batch(batch.drop(columns="Y"), labeled=False)
        except SchemaErrors as error:
            summary["scenarios"][name] = {
                "status": "blocked", "prediction_executed": False,
                "failure_count": len(error.failure_cases), "alerts": ["data_contract"],
            }
            continue
        metrics = evaluate(batch.Y, model.predict_proba(batch)[:, 1], threshold)
        if name == "control":
            control_f1 = metrics["f1"]
        tests = numerical_drift(reference, batch)
        features = [c for c, result in tests.items() if result["alert"]]
        quality_alert = control_f1 - metrics["f1"] > 0.05
        summary["scenarios"][name] = {
            "status": "accepted", "rows": len(batch), "metrics": metrics,
            "ks_tests": tests, "drift_features": features,
            "f1_drop_vs_control": control_f1 - metrics["f1"],
            "alerts": (["data_drift"] if features else []) +
                      (["performance_drop"] if quality_alert else []),
            "synthetic_labels": name == "concept_drift",
        }
        current = Dataset.from_pandas(batch[columns], data_definition=definition)
        snapshot = Report([DataDriftPreset()]).run(current, ref)
        snapshot.save_html(str(args.output / f"{name}.html"))
        snapshot.save_json(str(args.output / f"{name}.json"))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary["scenarios"].items():
        print(name, result["status"], result["alerts"])


if __name__ == "__main__":
    main()
