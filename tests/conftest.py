"""Тесты изолированы от .env, AWS, локальных CSV и обученных артефактов."""
import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["AWS_EC2_METADATA_DISABLED"] = "true"

import numpy as np
import pandas as pd
import pytest

from src.model import build_pipeline, prepare_data


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Реальный boto3.client запрещён в тестах; используйте mock")

    monkeypatch.setattr("boto3.client", forbidden)


@pytest.fixture
def sample_frame():
    n = 20
    frame = pd.DataFrame({
        "listing_id": np.arange(n), "snapshot_date": "2026-03-21",
        "latitude": np.linspace(51.4, 51.6, n), "longitude": np.linspace(-0.2, 0, n),
        "accommodates": np.tile([2, 4], n // 2), "bathrooms": np.ones(n),
        "bedrooms": np.tile([1, 2], n // 2), "beds": np.tile([1.0, 2.0], n // 2),
        "minimum_nights": np.ones(n), "neighbourhood_cleansed": np.tile(["A", "B"], n // 2),
        "property_type": "Apartment", "room_type": "Entire home/apt",
        "price": np.linspace(80, 200, n),
    })
    frame.loc[0, "beds"] = np.nan
    frame.loc[1, "room_type"] = None
    return frame


@pytest.fixture
def fitted_pipeline(sample_frame):
    X, y = prepare_data(sample_frame)
    model = build_pipeline().set_params(model__regressor__n_estimators=5, model__regressor__n_jobs=1)
    model.fit(X, y)
    return model
