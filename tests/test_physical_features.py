import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src import compare_features
from src.features.physics import (
    PHYSICAL_FEATURES, POWER, STRAIN, TEMPERATURE_DIFFERENCE, add_physical_features, documented_failure_rules,
)
from src.features.schema import FEATURE_COLUMNS
from src.models.boosting import build_classifier


def observations(*rows):
    return pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))


def test_physical_features_use_the_documented_units_and_keep_the_inputs():
    inputs = observations(("L", 300.0, 310.5, 1500, 40.0, 100))
    original = inputs.copy()
    result = add_physical_features(inputs)

    pd.testing.assert_frame_equal(inputs, original)
    assert result.loc[0, POWER] == pytest.approx(40 * 1500 * 2 * np.pi / 60)
    assert result.loc[0, TEMPERATURE_DIFFERENCE] == pytest.approx(10.5)
    assert result.loc[0, STRAIN] == 4000


@pytest.mark.parametrize("row,expected", [
    (("L", 300.0, 310.0, 1500, 40.0, 100), False),
    (("L", 302.0, 310.0, 1379, 40.0, 100), True),
    (("L", 302.0, 310.0, 1380, 40.0, 100), False),
    (("L", 300.0, 310.0, 1500, 20.0, 100), True),
    (("L", 300.0, 310.0, 2000, 50.0, 100), True),
    (("L", 300.0, 310.0, 1500, 50.0, 221), True),
    (("M", 300.0, 310.0, 1500, 50.0, 221), False),
    (("H", 300.0, 310.0, 1500, 50.0, 261), True),
])
def test_documented_rules_follow_each_published_limit(row, expected):
    assert documented_failure_rules(observations(row)).tolist() == [expected]


@pytest.mark.parametrize("name", compare_features.VARIANTS)
def test_variants_change_only_the_inputs(name):
    features = compare_features.VARIANTS[name]
    model = compare_features.build_variant(name)
    assert model[-1].get_params() == build_classifier().get_params()
    inputs = observations(
        ("L", 300.0, 310.0, 1500, 40.0, 100), ("M", 301.0, 310.5, 1400, 50.0, 20), ("H", 299.0, 309.0, 1700, 30.0, 5),
    )
    names = clone(model)[:-1].fit(inputs).get_feature_names_out()
    assert [column for column in names if column in PHYSICAL_FEATURES] == list(features)
    assert len(names) == 8 + len(features) and model[:-1].fit_transform(inputs).shape == (3, len(names))


def test_a_failure_with_two_modes_counts_once_in_each_mode():
    modes = pd.DataFrame({"TWF": [1, 0, 0, 1], "HDF": [1, 0, 0, 0], "PWF": 0, "OSF": 0})
    result = compare_features.failures_by_mode(modes, pd.Series([1, 1, 0, 0]), np.array([True, False, True, True]))
    assert result["TWF"] == result["HDF"] == {"failures": 1, "detected": 1}
    assert result["PWF"] == {"failures": 0, "detected": 0}
    assert result["no_listed_mode"] == {"failures": 1, "detected": 0}


def test_the_experiment_never_scores_the_test_split(monkeypatch, capsys):
    rng = np.random.default_rng(0)
    count = 400
    data = pd.DataFrame({
        "Type": rng.choice(["L", "M", "H"], count),
        "Air temperature [K]": rng.normal(300, 2, count), "Process temperature [K]": rng.normal(310, 1.5, count),
        "Rotational speed [rpm]": rng.integers(1200, 2800, count), "Torque [Nm]": rng.normal(40, 10, count),
        "Tool wear [min]": rng.integers(0, 250, count),
    })
    data["Machine failure"] = (data["Torque [Nm]"] > data["Torque [Nm]"].quantile(0.85)).astype(int)
    data[list(compare_features.FAILURE_MODES)] = 0
    splits = compare_features.split_dataset(data)

    class Guarded:
        train, validation = splits.train, splits.validation

        @property
        def test(self):
            raise AssertionError("The test split must stay unused.")

    class Inline:
        def __init__(self, *_): pass
        def __enter__(self): return self
        def __exit__(self, *_): return False

        def submit(self, function, *args):
            value = function(*args)
            return type("Job", (), {"result": lambda _self: value})()

    monkeypatch.setattr(compare_features, "load_dataset", lambda _path: (data, "0" * 64))
    monkeypatch.setattr(compare_features, "split_dataset", lambda _data: Guarded())
    monkeypatch.setattr(compare_features, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(compare_features, "CV_REPEATS", 1)
    monkeypatch.setattr("sys.argv", ["compare_features"])
    compare_features.main()

    report = json.loads(capsys.readouterr().out)
    assert report["test_split_scored"] is False and set(report["variants"]) == set(compare_features.VARIANTS)
    for result in report["variants"].values():
        assert result["validation"]["false_positives"] <= report["false_positive_budget"]
