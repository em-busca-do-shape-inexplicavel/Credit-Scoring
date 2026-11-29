"""Strict contracts and deterministic client-disjoint preparation."""

import pandera.pandas as pa
from sklearn.model_selection import train_test_split


def schema(labeled=True):
    columns = {f"X{i}": pa.Column(int, nullable=False) for i in range(1, 24)}
    columns.update({
        "ID": pa.Column(int, pa.Check.gt(0), unique=True),
        "X1": pa.Column(int, pa.Check.gt(0)),
        "X2": pa.Column(int, pa.Check.isin([1, 2])),
        "X3": pa.Column(int, pa.Check.isin(range(7))),
        "X4": pa.Column(int, pa.Check.isin(range(4))),
        "X5": pa.Column(int, pa.Check.in_range(18, 100)),
    })
    for i in range(6, 12):
        columns[f"X{i}"] = pa.Column(int, pa.Check.in_range(-2, 9))
    for i in range(18, 24):
        columns[f"X{i}"] = pa.Column(int, pa.Check.ge(0))
    if labeled:
        columns["Y"] = pa.Column(int, pa.Check.isin([0, 1]))
    return pa.DataFrameSchema(
        columns, strict=True, coerce=False,
        checks=pa.Check(lambda df: len(df) > 0, error="Empty batch"),
    )


def validate_batch(frame, *, labeled=True):
    """Raise SchemaErrors; never silently drop rows or repair invalid inputs."""
    return schema(labeled).validate(frame, lazy=True)


def prepare_splits(frame, seed=42):
    validated = validate_batch(frame)
    reference, remaining = train_test_split(
        validated, test_size=0.4, stratify=validated.Y, random_state=seed,
    )
    validation, remaining = train_test_split(
        remaining, test_size=0.75, stratify=remaining.Y, random_state=seed,
    )
    test, production = train_test_split(
        remaining, test_size=2 / 3, stratify=remaining.Y, random_state=seed,
    )
    return {name: part.reset_index(drop=True) for name, part in {
        "reference": reference, "validation": validation,
        "test": test, "production": production,
    }.items()}
