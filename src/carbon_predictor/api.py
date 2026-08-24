"""
Flask app factory serving both the browser calculator and a JSON REST API.

Both share one prediction path, so the UI and the API can never disagree.

  GET  /            browser form (INR grocery input)
  POST /predict     form post -> re-renders the page
  GET  /health      liveness + model-loaded check
  GET  /model-info  model version, feature schema, CV metrics, limitations
  POST /api/predict JSON in, JSON out (grocery spend in USD)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from . import features, inference

GLOBAL_AVG_KG = 4000  # reference line shown in the UI

# Set-valued fields arrive as repeated checkbox params rather than JSON lists.
FORM_LISTS = {"Recycling": "recycling", "Cooking_With": "cookingWith"}


def _record_from_form(form) -> dict[str, Any]:
    record = {k: v for k, v in form.items()}
    for field, param in FORM_LISTS.items():
        record[field] = [v.title() for v in form.getlist(param)]
    # The form collects INR; the model was trained on USD.
    if "Monthly Grocery Bill" in record:
        record["Monthly Grocery Bill"] = inference.inr_to_usd(record["Monthly Grocery Bill"])
    return record


def create_app(artifact_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["ARTIFACT_DIR"] = artifact_dir

    def _dir() -> Path | None:
        return app.config["ARTIFACT_DIR"]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/predict")
    def predict_form():
        try:
            value = inference.predict(_record_from_form(request.form), _dir())
        except features.SchemaError as exc:
            return render_template("index.html", error=str(exc)), 400
        except inference.ModelNotAvailable as exc:
            return render_template("index.html", error=str(exc)), 503
        return render_template(
            "index.html", prediction=round(value, 2), global_avg=GLOBAL_AVG_KG
        )

    @app.get("/health")
    def health():
        payload = inference.health(_dir())
        return jsonify(payload), (200 if payload["model_loaded"] else 503)

    @app.get("/model-info")
    def model_info():
        meta = inference.load_metadata(_dir())
        return jsonify({
            "model": meta.get("model", "CatBoostRegressor"),
            "trained_at": meta.get("trained_at"),
            "n_features": meta.get("n_features", features.N_FEATURES),
            "input_fields": features.INPUT_COLUMNS,
            "categorical_levels": features.CATEGORICAL,
            "units": meta.get("units", "kg CO2e per month"),
            "cv_protocol": meta.get("cv_protocol"),
            "cv_mae_mean": meta.get("cv_mae_mean"),
            "cv_rmse_mean": meta.get("cv_rmse_mean"),
            "limitation": meta.get("limitation"),
        })

    @app.post("/api/predict")
    def predict_json():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "request body must be a JSON object"}), 400
        try:
            value = inference.predict(payload, _dir())
        except features.SchemaError as exc:
            return jsonify({"error": str(exc)}), 400
        except inference.ModelNotAvailable as exc:
            return jsonify({"error": str(exc)}), 503
        meta = inference.load_metadata(_dir())
        return jsonify({
            "predicted_emission": round(value, 2),
            "units": "kg CO2e per month",
            "model_trained_at": meta.get("trained_at"),
        })

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

