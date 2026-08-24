"""API contract tests. Run against a stub artifact, so no real model is needed."""
from __future__ import annotations

import pytest

from carbon_predictor import inference
from carbon_predictor.api import create_app


@pytest.fixture
def client(stub_artifacts):
    inference.load_model.cache_clear()
    inference.load_metadata.cache_clear()
    app = create_app(artifact_dir=stub_artifacts)
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c
    inference.load_model.cache_clear()
    inference.load_metadata.cache_clear()


def test_health_ok_when_model_present(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["model_loaded"] is True


def test_health_degraded_when_model_missing(tmp_path):
    inference.load_model.cache_clear()
    app = create_app(artifact_dir=tmp_path)
    with app.test_client() as c:
        r = c.get("/health")
    inference.load_model.cache_clear()
    assert r.status_code == 503
    assert r.get_json()["model_loaded"] is False


def test_model_info_exposes_schema(client):
    body = client.get("/model-info").get_json()
    assert body["n_features"] == 44
    assert "Diet" in body["categorical_levels"]
    assert body["units"] == "kg CO2e per month"


def test_api_predict_returns_number(client, valid_record):
    r = client.post("/api/predict", json=valid_record)
    assert r.status_code == 200
    body = r.get_json()
    assert isinstance(body["predicted_emission"], (int, float))
    assert body["units"] == "kg CO2e per month"


def test_api_predict_rejects_missing_field(client, valid_record):
    del valid_record["Diet"]
    r = client.post("/api/predict", json=valid_record)
    assert r.status_code == 400
    assert "Diet" in r.get_json()["error"]


def test_api_predict_rejects_bad_category(client, valid_record):
    valid_record["Heating Energy Source"] = "nuclear"
    r = client.post("/api/predict", json=valid_record)
    assert r.status_code == 400


def test_api_predict_rejects_non_object_body(client):
    r = client.post("/api/predict", data="not json", content_type="application/json")
    assert r.status_code == 400


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Carbon Emission Calculator" in r.data


def test_form_post_renders_prediction(client, valid_record):
    form = {k: v for k, v in valid_record.items() if k not in ("Recycling", "Cooking_With")}
    form["recycling"] = ["paper", "metal"]
    form["cookingWith"] = ["stove"]
    r = client.post("/predict", data=form)
    assert r.status_code == 200
    assert b"Predicted Carbon Emission" in r.data


def test_form_post_shows_error_on_bad_input(client, valid_record):
    form = {k: v for k, v in valid_record.items() if k not in ("Recycling", "Cooking_With")}
    form["Diet"] = "carnivore"
    form["recycling"] = []
    form["cookingWith"] = []
    r = client.post("/predict", data=form)
    assert r.status_code == 400


def test_inr_conversion_is_applied():
    """The UI collects INR; the model expects USD."""
    assert inference.inr_to_usd(9500) == pytest.approx(100.0)
