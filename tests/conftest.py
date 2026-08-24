"""Shared fixtures. Tests never require the raw dataset or a trained artifact."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from carbon_predictor import features  # noqa: E402


@pytest.fixture
def valid_record() -> dict:
    """One complete, valid survey record (grocery bill already in USD)."""
    return {
        "Monthly Grocery Bill": 230.0,
        "Vehicle Monthly Distance Km": 210.0,
        "Waste Bag Weekly Count": 4.0,
        "How Long TV PC Daily Hour": 7.0,
        "How Many New Clothes Monthly": 26.0,
        "How Long Internet Daily Hour": 1.0,
        "Recycling": ["Paper", "Metal"],
        "Cooking_With": ["Stove", "Oven"],
        "Body Type": "overweight",
        "Sex": "female",
        "Diet": "pescatarian",
        "How Often Shower": "daily",
        "Heating Energy Source": "coal",
        "Vehicle Type": "public",
        "Social Activity": "often",
        "Frequency of Traveling by Air": "frequently",
        "Waste Bag Size": "large",
        "Energy efficiency": "No",
    }


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Small raw frame including `Transport`, to exercise the imputation path."""
    return pd.DataFrame([
        {
            "Body Type": "normal", "Sex": "male", "Diet": "vegan",
            "How Often Shower": "daily", "Heating Energy Source": "wood",
            "Transport": "walk/bicycle", "Vehicle Type": None,
            "Social Activity": "never", "Monthly Grocery Bill": 100,
            "Frequency of Traveling by Air": "never",
            "Vehicle Monthly Distance Km": 0, "Waste Bag Size": "small",
            "Waste Bag Weekly Count": 1, "How Long TV PC Daily Hour": 2,
            "How Many New Clothes Monthly": 3, "How Long Internet Daily Hour": 4,
            "Energy efficiency": "Yes", "Recycling": "['Paper']",
            "Cooking_With": "['Stove', 'Oven']",
        },
        {
            "Body Type": "obese", "Sex": "female", "Diet": "omnivore",
            "How Often Shower": "twice a day", "Heating Energy Source": "coal",
            "Transport": "private", "Vehicle Type": "petrol",
            "Social Activity": "often", "Monthly Grocery Bill": 300,
            "Frequency of Traveling by Air": "very frequently",
            "Vehicle Monthly Distance Km": 900, "Waste Bag Size": "extra large",
            "Waste Bag Weekly Count": 7, "How Long TV PC Daily Hour": 12,
            "How Many New Clothes Monthly": 30, "How Long Internet Daily Hour": 10,
            "Energy efficiency": "No", "Recycling": "[]",
            "Cooking_With": "['Microwave']",
        },
    ])


@pytest.fixture
def stub_artifacts(tmp_path, raw_frame) -> Path:
    """A tiny trained pipeline so API tests need no real model."""
    import joblib

    X = features.build_features(raw_frame)
    y = pd.Series([1500.0, 3200.0])
    pipe = Pipeline([("scaler", StandardScaler()), ("model", DummyRegressor(strategy="mean"))])
    pipe.fit(X, y)

    joblib.dump(pipe, tmp_path / "model.joblib")
    (tmp_path / "metadata.json").write_text(
        '{"model": "DummyRegressor", "trained_at": "2026-01-01T00:00:00+00:00",'
        ' "n_features": 44, "units": "kg CO2e per month"}',
        encoding="utf-8",
    )
    return tmp_path

