import numpy as np
import pandas as pd

from credit_scoring.model import NUMERIC, build_model, evaluate, select_threshold


def test_pipeline_excludes_id_target_and_sex():
    frame = pd.DataFrame({f"X{i}": np.arange(40) % 3 for i in range(1, 24)})
    frame["ID"] = np.arange(40)
    frame["Y"] = np.arange(40) % 2
    model = build_model().fit(frame, frame.Y)
    original = model.predict_proba(frame)
    changed = frame.assign(ID=-100, Y=1, X2=999)
    np.testing.assert_array_equal(original, model.predict_proba(changed))
    scaler = model["preprocessing"].named_transformers_["numeric"]
    np.testing.assert_allclose(scaler.mean_, frame[NUMERIC].mean())
    before = scaler.mean_.copy()
    model.predict_proba(frame.assign(X1=100000))
    np.testing.assert_array_equal(before, scaler.mean_)


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.2, 0.3, 0.4])
    threshold = select_threshold(y, probability)
    assert 0.2 < threshold <= 0.3
    metrics = evaluate(y, probability, threshold)
    assert metrics["f1"] == 1
    assert metrics["roc_auc"] == 1
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
