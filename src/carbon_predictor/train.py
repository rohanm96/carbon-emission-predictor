"""
Fit the production pipeline and write a self-describing artifact.

The scaler and estimator are serialised as ONE object. Inference therefore
cannot apply different preprocessing than training did - the failure mode where
a service returns HTTP 200 while every prediction is quietly wrong.

Run:  python -m carbon_predictor.train
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from catboost import CatBoostRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import features

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "raw" / "Carbon Emission.csv"
DEFAULT_OUT = ROOT / "artifacts"
SEED = 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", CatBoostRegressor(verbose=False, random_seed=SEED)),
    ])


def train(data_path: Path = DEFAULT_DATA, out_dir: Path = DEFAULT_OUT) -> Path:
    X, y = features.load_raw(str(data_path))
    if list(X.columns) != features.FEATURE_ORDER:
        raise RuntimeError("feature order drifted from the canonical contract")

    pipe = build_pipeline()
    pipe.fit(X, y)

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = out_dir / "model.joblib"
    joblib.dump(pipe, artifact)

    metadata = {
        "model": "CatBoostRegressor",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": int(len(X)),
        "n_features": features.N_FEATURES,
        "feature_order": features.FEATURE_ORDER,
        "target": features.TARGET,
        "units": "kg CO2e per month",
        "random_seed": SEED,
        "data_sha256": _sha256(data_path),
        # Headline metrics come from 10-fold CV (see reports/cv_results.txt),
        # not from this fit - a model refit on all data has no held-out score.
        "cv_protocol": "10-fold KFold(shuffle=True, random_state=0), scaling fitted in-fold",
        "cv_mae_mean": 64.42,
        "cv_mae_std": 1.84,
        "cv_rmse_mean": 88.79,
        "cv_rmse_std": 2.78,
        "cv_r2_mean": 0.9924,
        "limitation": (
            "Source dataset is synthetically generated; the near-perfect R2 reflects "
            "a near-deterministic generator rather than real-world predictive skill."
        ),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"wrote {artifact} ({artifact.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {out_dir / 'metadata.json'}")
    return artifact


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the carbon footprint pipeline.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    train(args.data, args.out)


if __name__ == "__main__":
    main()
