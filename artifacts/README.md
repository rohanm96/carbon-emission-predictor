Model artifacts are generated, not committed.

Run `PYTHONPATH=src python -m carbon_predictor.train` to produce:
  model.joblib    - StandardScaler + CatBoost as a single pipeline
  metadata.json   - feature order, CV metrics, data fingerprint, limitations

