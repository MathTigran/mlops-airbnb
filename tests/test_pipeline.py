import numpy as np
from sklearn.pipeline import Pipeline

from src.model import NUMERIC, load_pipeline, prepare_data, save_pipeline


def test_preprocessing_and_prediction_count(sample_frame, fitted_pipeline):
    X, _ = prepare_data(sample_frame)
    new = X.iloc[:3].copy()
    new["room_type"] = "Unknown category"
    new["beds"] = np.nan
    before = fitted_pipeline.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"].statistics_.copy()
    transformed = fitted_pipeline.named_steps["preprocessor"].transform(new)
    assert transformed.shape[0] == 3
    assert transformed.shape[1] > len(NUMERIC)
    prediction = fitted_pipeline.predict(new)
    assert prediction.shape == (3,)
    assert np.isfinite(prediction).all() and (prediction > 0).all()
    imputer = fitted_pipeline.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
    np.testing.assert_array_equal(imputer.statistics_, before)
    np.testing.assert_allclose(before[NUMERIC.index("beds")], X["beds"].median())


def test_pickle_roundtrip_without_fit(sample_frame, fitted_pipeline, tmp_path, monkeypatch):
    X, _ = prepare_data(sample_frame)
    expected = fitted_pipeline.predict(X)
    path = tmp_path / "nested" / "model.pkl"
    save_pipeline(fitted_pipeline, path)

    def no_fit(*args, **kwargs):
        raise AssertionError("Загрузка и predict не должны вызывать fit")

    monkeypatch.setattr(Pipeline, "fit", no_fit)
    restored = load_pipeline(path)
    assert isinstance(restored, Pipeline)
    np.testing.assert_allclose(expected, restored.predict(X), rtol=1e-12, atol=1e-10)
