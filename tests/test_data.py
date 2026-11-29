import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from credit_scoring.data import prepare_splits, validate_batch


@pytest.fixture
def frame():
    data = pd.DataFrame({f"X{i}": [1] * 100 for i in range(1, 24)})
    data["ID"] = range(1, 101)
    data["X5"] = 30
    data["Y"] = [0, 1] * 50
    return data


@pytest.mark.parametrize("column,value", [
    ("X5", 17), ("X5", 101), ("X1", -1), ("X2", 3),
    ("X3", 7), ("X4", 4), ("X6", 10), ("X18", -1), ("Y", 2),
    ("X1", None),
])
def test_invalid_values_blocked(frame, column, value):
    frame.loc[0, column] = value
    with pytest.raises(SchemaErrors):
        validate_batch(frame)


def test_schema_and_unique_ids(frame):
    for invalid in [frame.drop(columns="X1"), frame.assign(extra=1),
                    pd.concat([frame, frame.iloc[:1]]), frame.iloc[:0]]:
        with pytest.raises(SchemaErrors):
            validate_batch(invalid)


def test_production_requires_no_target(frame):
    validate_batch(frame.drop(columns="Y"), labeled=False)
    with pytest.raises(SchemaErrors):
        validate_batch(frame, labeled=False)


def test_preserves_observed_codes_and_negative_bills(frame):
    frame.loc[0, ["X3", "X4", "X6", "X12"]] = [0, 0, -2, -500]
    pd.testing.assert_frame_equal(validate_batch(frame), frame)


def test_splits_disjoint_complete_reproducible(frame):
    parts = prepare_splits(frame)
    assert [len(p) for p in parts.values()] == [60, 10, 10, 20]
    ids = [set(p.ID) for p in parts.values()]
    assert set.union(*ids) == set(frame.ID)
    assert sum(map(len, ids)) == len(set.union(*ids))
    for name, part in parts.items():
        pd.testing.assert_frame_equal(part, prepare_splits(frame)[name])
