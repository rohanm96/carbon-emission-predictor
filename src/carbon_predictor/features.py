"""
Feature construction: raw survey record -> 44 model features.

The canonical column order defined here is the contract between training and
serving. `train.py` fits on this order and `inference.py` reproduces it, so the
two can never silently diverge.

Encoding rules (identical to the published ICPCSN 2025 model):
  * `Vehicle Type` is null when `Transport` is public/walk-bicycle, so it is
    imputed from `Transport` and `Transport` is then dropped as redundant.
  * `Recycling` and `Cooking_With` are set-valued (a person can recycle paper
    AND glass), so they are multi-hot encoded rather than one-hot.
  * Remaining categoricals are one-hot with the first alphabetical level
    dropped, avoiding the dummy-variable trap for the linear baselines.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import Any

import pandas as pd

TARGET = "CarbonEmission"

NUMERIC = [
    "Monthly Grocery Bill",
    "Vehicle Monthly Distance Km",
    "Waste Bag Weekly Count",
    "How Long TV PC Daily Hour",
    "How Many New Clothes Monthly",
    "How Long Internet Daily Hour",
]

# set-valued columns -> the members they expand into
MULTI_HOT = {
    "Recycling": ["Paper", "Plastic", "Metal", "Glass"],
    "Cooking_With": ["Stove", "Oven", "Microwave", "Grill", "Airfryer"],
}

# one-hot columns -> every level, alphabetically. The first is the dropped
# baseline, so it never appears as a feature.
CATEGORICAL = {
    "Body Type": ["normal", "obese", "overweight", "underweight"],
    "Sex": ["female", "male"],
    "Diet": ["omnivore", "pescatarian", "vegan", "vegetarian"],
    "How Often Shower": ["daily", "less frequently", "more frequently", "twice a day"],
    "Heating Energy Source": ["coal", "electricity", "natural gas", "wood"],
    "Vehicle Type": ["diesel", "electric", "hybrid", "lpg", "petrol", "public", "walk/bicycle"],
    "Social Activity": ["never", "often", "sometimes"],
    "Frequency of Traveling by Air": ["frequently", "never", "rarely", "very frequently"],
    "Waste Bag Size": ["extra large", "large", "medium", "small"],
    "Energy efficiency": ["No", "Sometimes", "Yes"],
}

# The web form submits shorter labels than the training data uses. Mapping them
# here keeps the UI free to use friendly wording without drifting from the model.
ALIASES = {
    "How Often Shower": {"less": "less frequently", "more": "more frequently"},
    "Frequency of Traveling by Air": {"very frequent": "very frequently", "frequent": "frequently"},
}

INPUT_COLUMNS = NUMERIC + list(MULTI_HOT) + list(CATEGORICAL)


def _feature_order() -> list[str]:
    cols = list(NUMERIC)
    for src, members in MULTI_HOT.items():
        cols += [f"{src}_{m}" for m in members]
    for src, levels in CATEGORICAL.items():
        cols += [f"{src}_{lvl}" for lvl in levels[1:]]  # drop-first
    return cols


FEATURE_ORDER = _feature_order()
N_FEATURES = len(FEATURE_ORDER)  # 44


class SchemaError(ValueError):
    """Raised when an input record is missing fields or uses unknown levels."""


def _as_set(value: Any) -> set[str]:
    """Parse a set-valued cell. Accepts a list, or its string repr from CSV."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        text = str(value).strip()
        try:
            parsed = ast.literal_eval(text)
            items = parsed if isinstance(parsed, (list, tuple, set)) else [parsed]
        except (ValueError, SyntaxError):
            items = [p for p in text.strip("[]").replace("'", "").split(",") if p.strip()]
    return {str(i).strip().title() for i in items if str(i).strip()}


def normalise(record: Mapping[str, Any]) -> dict[str, Any]:
    """Apply form-value aliases and coerce numerics. Raises SchemaError."""
    out = dict(record)

    for col, alias in ALIASES.items():
        if col in out and out[col] in alias:
            out[col] = alias[out[col]]

    missing = [c for c in INPUT_COLUMNS if c not in out]
    if missing:
        raise SchemaError(f"missing required fields: {sorted(missing)}")

    for col in NUMERIC:
        try:
            out[col] = float(out[col])
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"'{col}' must be numeric, got {out[col]!r}") from exc
        if out[col] < 0:
            raise SchemaError(f"'{col}' must be non-negative, got {out[col]}")

    for col, levels in CATEGORICAL.items():
        if out[col] not in levels:
            raise SchemaError(f"'{col}' must be one of {levels}, got {out[col]!r}")

    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw survey frame -> 44 model features in the canonical order."""
    df = df.copy()

    # `Vehicle Type` is blank for non-drivers; recover it from `Transport`.
    if "Transport" in df.columns:
        if "Vehicle Type" not in df.columns:
            df["Vehicle Type"] = pd.NA
        df["Vehicle Type"] = df["Vehicle Type"].fillna(df["Transport"])
        df = df.drop(columns=["Transport"])

    for col, alias in ALIASES.items():
        if col in df.columns:
            df[col] = df[col].replace(alias)

    out = pd.DataFrame(index=df.index)

    for col in NUMERIC:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for src, members in MULTI_HOT.items():
        sets = df[src].map(_as_set)
        for m in members:
            out[f"{src}_{m}"] = sets.map(lambda s, m=m: int(m in s))

    for src, levels in CATEGORICAL.items():
        for lvl in levels[1:]:  # drop-first
            out[f"{src}_{lvl}"] = (df[src] == lvl).astype(int)

    return out[FEATURE_ORDER]


def record_to_frame(record: Mapping[str, Any]) -> pd.DataFrame:
    """Validate a single record and build its one-row feature frame."""
    return build_features(pd.DataFrame([normalise(record)]))


def load_raw(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read the raw survey CSV and split features from target."""
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise SchemaError(f"'{TARGET}' column not found in {path}")
    return build_features(df.drop(columns=[TARGET])), df[TARGET]

