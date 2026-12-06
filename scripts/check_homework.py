"""Проверки ДЗ1 без S3; используются локальные data/train.csv и model.pkl."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError, EndpointConnectionError
from fastapi.testclient import TestClient

from src.api import create_app
from src.data import read_data, read_s3_csv
from src.model import FEATURES, load_pipeline, save_pipeline, split_data


def main():
    frame = pd.read_csv("data/train.csv")
    _, X_test, _, _ = split_data(frame)
    model = load_pipeline("artifacts/model.pkl")
    expected = model.predict(X_test)
    with TemporaryDirectory() as directory:
        model_path = Path(directory) / "model.pkl"
        save_pipeline(model, model_path)
        np.testing.assert_allclose(expected, load_pipeline(model_path).predict(X_test), rtol=1e-12)
        with TestClient(create_app(model_path)) as client:
            assert client.get("/health").status_code == 200
            body = json.loads(Path("examples/request.json").read_text())
            response = client.post("/predict", json=body)
            assert response.status_code == 200, response.text
            expected_single = model.predict(pd.DataFrame(body["instances"], columns=FEATURES))
            np.testing.assert_allclose(response.json()["predictions"], expected_single, rtol=1e-12)
            unknown = dict(body["instances"][0], room_type="Unknown category", beds=None)
            response = client.post("/predict", json={"instances": [unknown, unknown]})
            assert response.status_code == 200, response.text
            assert len(response.json()["predictions"]) == 2
            assert np.isfinite(response.json()["predictions"]).all()
            minimal = {"latitude": 51.5, "longitude": -0.1, "accommodates": 2}
            assert client.post("/predict", json={"instances": [minimal]}).status_code == 200
            for invalid in [[], [{}], [dict(unknown, latitude=100)], [dict(unknown, price=100)], [dict(unknown, beds="bad")]]:
                assert client.post("/predict", json={"instances": invalid}).status_code == 422
        try:
            with TestClient(create_app(Path(directory) / "absent.pkl")):
                pass
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("API должен завершать запуск без готовой модели")
        local = Path(directory) / "sample.csv"
        small = pd.DataFrame({"value": [1, 2]})
        small.to_csv(local, index=False)
        for failure in [ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject"), EndpointConnectionError(endpoint_url="https://example.invalid")]:
            with patch("src.data.read_s3_csv", side_effect=failure):
                output = io.StringIO()
                with redirect_stdout(output):
                    pd.testing.assert_frame_equal(read_data("bucket", "key", local), small)
                assert "локальному" in output.getvalue()
                try:
                    read_data("bucket", "key")
                except type(failure):
                    pass
                else:
                    raise AssertionError("Исходная ошибка должна быть видна")
        with patch("src.data.s3_client") as factory:
            factory.return_value.get_object.return_value = {"Body": io.BytesIO(b'a,b\n1,2\n3,4,5\n')}
            try:
                read_data("bucket", "key", local)
            except pd.errors.ParserError:
                pass
            else:
                raise AssertionError("Ошибка формата CSV не должна скрываться fallback")
    print("OK: pickle round-trip, API predictions/validation/startup, S3 fallback and CSV errors")


if __name__ == "__main__":
    main()
