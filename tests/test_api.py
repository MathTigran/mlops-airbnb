import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from src.api import create_app
from src.model import FEATURES, save_pipeline


@pytest.fixture
def client(tmp_path, fitted_pipeline, monkeypatch):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)

    def no_fit(*args, **kwargs):
        raise AssertionError("API не должен обучать модель")

    monkeypatch.setattr(Pipeline, "fit", no_fit)
    with TestClient(create_app(path)) as client:
        yield client


def test_predict_matches_pipeline(client, fitted_pipeline, sample_frame):
    records = sample_frame[FEATURES].iloc[2:4].to_dict(orient="records")
    response = client.post("/predict", json={"instances": records})
    assert response.status_code == 200
    expected = fitted_pipeline.predict(pd.DataFrame(records, columns=FEATURES))
    np.testing.assert_allclose(response.json()["predictions"], expected, rtol=1e-12)
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_accepts_missing_and_unknown_categories(client):
    item = {"latitude": 51.5, "longitude": -0.1, "accommodates": 2, "room_type": "Unknown", "beds": None}
    response = client.post("/predict", json={"instances": [item, item]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2 and np.isfinite(predictions).all()


@pytest.mark.parametrize("instances", [[], [{}], [{"latitude": 100, "longitude": 0, "accommodates": 2}],
    [{"latitude": 51.5, "longitude": 0, "accommodates": 0}],
    [{"latitude": 51.5, "longitude": 0, "accommodates": 2, "price": 100}]])
def test_predict_rejects_invalid_input(client, instances):
    assert client.post("/predict", json={"instances": instances}).status_code == 422


def test_missing_model_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(tmp_path / "missing.pkl")):
            pass
