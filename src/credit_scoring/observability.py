"""Centralize aggregate scenario outcomes without client data."""

import mlflow


def log_scenarios(summary, output):
    """Child runs import completed scenario results, not measured stage timings."""
    for name, result in summary["scenarios"].items():
        with mlflow.start_run(run_name=name, nested=True,
                              experiment_id=mlflow.active_run().info.experiment_id):
            blocked = result["status"] == "blocked"
            mlflow.set_tags({"scenario": name, "ingestion_status": result["status"],
                             "record_kind": "scenario_result_import",
                             "synthetic_labels": result.get("synthetic_labels", False)})
            mlflow.log_metrics({
                "batch_blocked": int(blocked), "alert_count": len(result["alerts"]),
                "rows_accepted": 0 if blocked else result["rows"],
                "drift_feature_count": len(result.get("drift_features", [])),
                "validation_failure_count": result.get("failure_count", 0),
            })
            mlflow.log_dict(result, "result.json")
            mlflow.log_dict({"event": "batch_blocked" if blocked else "batch_processed",
                             "alerts": result["alerts"], "scenario": name,
                             "run_id": mlflow.active_run().info.run_id}, "event.json")
            if not blocked:
                mlflow.log_metrics({k: v for k, v in result["metrics"].items()
                                    if isinstance(v, (float, int))})
                mlflow.log_metric("f1_drop_vs_control", result["f1_drop_vs_control"])
                for suffix in ["html", "json"]:
                    mlflow.log_artifact(str(output / f"{name}.{suffix}"), "reports")
            else:
                # Successful detection, but explicitly failed ingestion, not a green batch.
                mlflow.end_run(status="FAILED")
