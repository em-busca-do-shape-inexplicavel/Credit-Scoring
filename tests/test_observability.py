import mlflow
from mlflow import MlflowClient

from credit_scoring.observability import log_scenarios


def test_blocked_child_and_parent_link(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'test.db'}")
    experiment = mlflow.create_experiment("test", artifact_location=(tmp_path / "artifacts").as_uri())
    result = {"status": "blocked", "prediction_executed": False,
              "failure_count": 1, "alerts": ["data_contract"]}
    with mlflow.start_run(experiment_id=experiment) as parent:
        log_scenarios({"scenarios": {"invalid": result}}, tmp_path)
        assert mlflow.active_run().info.run_id == parent.info.run_id
    children = MlflowClient().search_runs([experiment], f"tags.mlflow.parentRunId = '{parent.info.run_id}'")
    assert len(children) == 1
    assert children[0].info.status == "FAILED"
    assert children[0].data.metrics["rows_accepted"] == 0
    assert children[0].data.metrics["alert_count"] == 1


def test_accepted_child_metrics_and_artifacts(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'test.db'}")
    experiment = mlflow.create_experiment("accepted", artifact_location=(tmp_path / "artifacts").as_uri())
    for suffix in ["html", "json"]:
        (tmp_path / f"control.{suffix}").write_text("{}")
    result = {"status": "accepted", "rows": 20, "alerts": [],
              "metrics": {"f1": 0.5, "confusion_matrix": [[5, 5], [5, 5]]},
              "f1_drop_vs_control": 0, "drift_features": []}
    with mlflow.start_run(experiment_id=experiment) as parent:
        log_scenarios({"scenarios": {"control": result}}, tmp_path)
    client = MlflowClient()
    children = client.search_runs([experiment], f"tags.mlflow.parentRunId = '{parent.info.run_id}'")
    assert len(children) == 1
    child = children[0]
    assert child.info.status == "FINISHED"
    assert child.data.metrics["f1"] == 0.5
    assert child.data.metrics["rows_accepted"] == 20
    assert len(client.list_artifacts(child.info.run_id, "reports")) == 2
