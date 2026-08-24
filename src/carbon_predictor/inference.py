"""
Prediction service. Loads the artifact once and reuses it.

The legacy app called `pickle.load` inside the request handler, which reopened
a 1 MB file on every call and leaked the handle. Here the artifact is cached at
module level and loaded on first use (or eagerly at app startup).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from . import features

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts"

# The model expects grocery spend in USD; the web form collects INR.
# Named and dated so the conversion is auditable rather than a magic number.
INR_PER_USD = 95.0  # as of 2026-08-24


class ModelNotAvailable(RuntimeError):
    """Raised when the serialized pipeline is missing."""


@lru_cache(maxsize=1)
def load_model(artifact_dir: Path | None = None):
    d = Path(artifact_dir or ARTIFACT_DIR)
    path = d / "model.joblib"
    if not path.exists():
        raise ModelNotAvailable(
            f"{path} not found. Run `python -m carbon_predictor.train` first."
        )
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_metadata(artifact_dir: Path | None = None) -> dict[str, Any]:
    d = Path(artifact_dir or ARTIFACT_DIR)
    path = d / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def inr_to_usd(amount: float) -> float:
    """Convert grocery spend at the UI boundary into the model's unit."""
    return float(amount) / INR_PER_USD


def predict(record: Mapping[str, Any], artifact_dir: Path | None = None) -> float:
    """Predict monthly kg CO2e for one validated record."""
    X = features.record_to_frame(record)
    model = load_model(artifact_dir)
    return float(model.predict(X)[0])


def health(artifact_dir: Path | None = None) -> dict[str, Any]:
    try:
        load_model(artifact_dir)
    except ModelNotAvailable as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}
    return {"status": "ok", "model_loaded": True}
