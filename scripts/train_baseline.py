"""Fit only reference data, select a threshold on validation, evaluate held-out test."""

import argparse
import hashlib
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning

from credit_scoring.data import validate_batch
from credit_scoring.model import build_model, evaluate, select_threshold


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data/processed")
    parser.add_argument("--output", type=Path, default=root / "models/baseline.joblib")
    parser.add_argument("--report", type=Path, default=root / "reports/baseline.json")
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("Choose new model and report paths; never overwrite evidence.")
    frames = {n: validate_batch(pd.read_csv(args.data_dir / f"{n}.csv"))
              for n in ["reference", "validation", "test"]}
    ids = [set(f.ID) for f in frames.values()]
    if sum(map(len, ids)) != len(set.union(*ids)):
        raise ValueError("Client overlap between splits")
    train, validation, test = (frames[n] for n in frames)
    model = build_model()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train.drop(columns="Y"), train.Y)
    dummy = DummyClassifier(strategy="prior").fit(train[["X1"]], train.Y)
    threshold = select_threshold(validation.Y, model.predict_proba(validation)[:, 1])
    results = {}
    for name, frame in [("validation", validation), ("test", test)]:
        probability = model.predict_proba(frame)[:, 1]
        results[name] = {
            "logistic_selected": evaluate(frame.Y, probability, threshold),
            "logistic_0_5": evaluate(frame.Y, probability, 0.5),
            "dummy_prior": evaluate(frame.Y, dummy.predict_proba(frame[["X1"]])[:, 1], 0.5),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold}, args.output)
    reloaded = joblib.load(args.output)
    if not (reloaded["pipeline"].predict_proba(validation) == model.predict_proba(validation)).all():
        raise AssertionError("Serialization changed predictions")
    report = {
        "threshold_policy": "Max validation F1 on fixed 0.05..0.95 grid, step 0.01",
        "training_rows": len(train), "production_used": False,
        "versions": {p: version(p) for p in ["scikit-learn", "pandas", "numpy", "joblib"]},
        "source_hashes": {n: hashlib.sha256((args.data_dir / f"{n}.csv").read_bytes()).hexdigest() for n in frames},
        "model_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "metrics": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
