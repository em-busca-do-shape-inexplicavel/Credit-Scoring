import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from credit_scoring.data import validate_batch
from credit_scoring.drift import numerical_drift, scenarios


def fixture_data():
    frame = pd.DataFrame({f"X{i}": [1] * 100 for i in range(1, 24)})
    frame["ID"] = range(1, 101)
    frame["X5"] = 30
    frame["Y"] = [0, 1] * 50
    return frame


def test_scenarios_preserve_source_and_contract_gate():
    frame = fixture_data()
    before = frame.copy(deep=True)
    cases = scenarios(frame)
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(cases["control"], frame)
    with pytest.raises(SchemaErrors):
        validate_batch(cases["invalid"])
    validate_batch(cases["data_drift"])
    validate_batch(cases["concept_drift"])
    pd.testing.assert_frame_equal(cases["concept_drift"].drop(columns="Y"), frame.drop(columns="Y"))
    assert cases["concept_drift"].Y.equals(1 - frame.Y)


def test_numeric_detector_control_and_shift():
    frame = fixture_data()
    assert not any(t["alert"] for t in numerical_drift(frame, frame).values())
    detected = numerical_drift(frame, scenarios(frame)["data_drift"])
    assert detected["X1"]["alert"] and detected["X18"]["alert"]
