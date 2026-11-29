"""Execute monitoring and centralize sanitized evidence in local MLflow (Linux)."""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import mlflow

from credit_scoring.observability import log_scenarios


def main():
    root = Path(__file__).resolve().parents[1]
    tracking = root / "tracking"
    tracking.mkdir(exist_ok=True)
    os.environ["DO_NOT_TRACK"] = "1"
    mlflow.set_tracking_uri(f"sqlite:///{tracking / 'mlflow.db'}")
    experiment = mlflow.get_experiment_by_name("credit-scoring-monitoring")
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            "credit-scoring-monitoring", artifact_location=(tracking / "artifacts").as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id
    output = tracking / "executions" / uuid4().hex
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with mlflow.start_run(experiment_id=experiment_id, run_name="monitoring-pipeline") as run:
        mlflow.set_tag("record_kind", "pipeline_execution")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
        mlflow.log_params({"source_commit": revision, "working_tree_dirty": dirty})
        mlflow.log_dict({"event": "pipeline_started", "run_id": run.info.run_id}, "start.json")
        try:
            subprocess.run(
                [sys.executable, str(root / "scripts/run_drift.py"), "--output", str(output)],
                cwd=root, check=True, capture_output=True, timeout=300,
            )
            summary = json.loads((output / "summary.json").read_text())
            mlflow.log_dict(summary, "summary.json")
            mlflow.log_params({"model_sha256": summary["model_sha256"],
                               "threshold": summary["threshold"]})
            log_scenarios(summary, output)
            mlflow.log_metrics({"pipeline_success": 1,
                                "alert_count": sum(len(r["alerts"]) for r in summary["scenarios"].values()),
                                "blocked_batches": sum(r["status"] == "blocked" for r in summary["scenarios"].values())})
            mlflow.log_dict({"event": "pipeline_completed", "run_id": run.info.run_id}, "end.json")
        except Exception as error:
            mlflow.log_metric("pipeline_success", 0)
            # Never upload subprocess stderr or exception messages (may contain row values).
            mlflow.log_dict({"event": "pipeline_failed", "error_type": type(error).__name__,
                             "run_id": run.info.run_id}, "end.json")
            raise RuntimeError("Monitoring failed; sanitized event recorded in MLflow") from None
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            mlflow.log_metrics({"pipeline_duration_seconds": time.perf_counter() - start,
                                "child_cpu_seconds": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
                                "child_peak_rss_mib": after.ru_maxrss / 1024})
        print("MLflow parent run:", run.info.run_id)


if __name__ == "__main__":
    main()
