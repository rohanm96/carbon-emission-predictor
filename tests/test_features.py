"""Feature contract tests. These guard the train/serve boundary."""
from __future__ import annotations

import pandas as pd
import pytest

from carbon_predictor import features


def test_feature_count_is_44():
    assert features.N_FEATURES == 44
    assert len(features.FEATURE_ORDER) == 44
    assert len(set(features.FEATURE_ORDER)) == 44, "duplicate feature names"


def test_drop_first_baseline_never_becomes_a_feature():
    """The first alphabetical level of each categorical must be absent."""
    for col, levels in features.CATEGORICAL.items():
        assert f"{col}_{levels[0]}" not in features.FEATURE_ORDER


def test_batch_and_single_record_produce_identical_columns(valid_record, raw_frame):
    """The exact bug class this repo exists to prevent: train/serve column drift."""
    batch = features.build_features(raw_frame)
    single = features.record_to_frame(valid_record)
    assert list(batch.columns) == features.FEATURE_ORDER
    assert list(single.columns) == features.FEATURE_ORDER


def test_transport_imputes_vehicle_type(raw_frame):
    out = features.build_features(raw_frame)
    # row 0 has Transport='walk/bicycle' with a null Vehicle Type
    assert out.loc[0, "Vehicle Type_walk/bicycle"] == 1
    # row 1 keeps its explicit 'petrol'
    assert out.loc[1, "Vehicle Type_petrol"] == 1


def test_diesel_is_the_dropped_baseline(valid_record):
    valid_record["Vehicle Type"] = "diesel"
    row = features.record_to_frame(valid_record).iloc[0]
    vehicle_cols = [c for c in features.FEATURE_ORDER if c.startswith("Vehicle Type_")]
    assert row[vehicle_cols].sum() == 0, "diesel must encode as all-zeros"


def test_multi_hot_allows_multiple_members(valid_record):
    row = features.record_to_frame(valid_record).iloc[0]
    assert row["Recycling_Paper"] == 1
    assert row["Recycling_Metal"] == 1
    assert row["Recycling_Plastic"] == 0
    assert row["Cooking_With_Stove"] == 1
    assert row["Cooking_With_Oven"] == 1


def test_empty_set_valued_field_is_all_zeros(valid_record):
    valid_record["Recycling"] = []
    row = features.record_to_frame(valid_record).iloc[0]
    assert all(row[f"Recycling_{m}"] == 0 for m in features.MULTI_HOT["Recycling"])


def test_string_repr_of_list_parses(raw_frame):
    out = features.build_features(raw_frame)
    assert out.loc[0, "Recycling_Paper"] == 1
    assert out.loc[1, "Cooking_With_Microwave"] == 1


@pytest.mark.parametrize("field,form_value,expected", [
    ("How Often Shower", "less", "How Often Shower_less frequently"),
    ("How Often Shower", "more", "How Often Shower_more frequently"),
    ("Frequency of Traveling by Air", "very frequent", "Frequency of Traveling by Air_very frequently"),
])
def test_form_aliases_map_to_training_levels(valid_record, field, form_value, expected):
    valid_record[field] = form_value
    assert features.record_to_frame(valid_record).iloc[0][expected] == 1


def test_missing_field_raises(valid_record):
    del valid_record["Diet"]
    with pytest.raises(features.SchemaError, match="missing required fields"):
        features.normalise(valid_record)


def test_unknown_category_raises(valid_record):
    valid_record["Diet"] = "carnivore"
    with pytest.raises(features.SchemaError, match="Diet"):
        features.normalise(valid_record)


def test_non_numeric_raises(valid_record):
    valid_record["Monthly Grocery Bill"] = "lots"
    with pytest.raises(features.SchemaError, match="must be numeric"):
        features.normalise(valid_record)


def test_negative_numeric_raises(valid_record):
    valid_record["Waste Bag Weekly Count"] = -1
    with pytest.raises(features.SchemaError, match="non-negative"):
        features.normalise(valid_record)


def test_features_are_all_numeric(raw_frame):
    out = features.build_features(raw_frame)
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in out.columns)

