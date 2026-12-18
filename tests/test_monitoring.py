import numpy as np
import pandas as pd
import pytest

from src.monitoring import clean_predictions, describe_predictions, histogram_data, quantile_data


def test_clean_predictions_reports_rejected_rows_and_keeps_labels():
    frame = pd.DataFrame({"estimate": ["10", "20", "bad", None, np.inf, -1], "y_true": [12, 18, 30, 40, 50, 60]})
    result, rejected = clean_predictions(frame, "estimate")
    assert rejected == 4
    assert result["prediction"].tolist() == [10, 20]
    assert result["y_true"].tolist() == [12, 18]
    assert describe_predictions(result)["Медиана"] == 15


@pytest.mark.parametrize("frame", [pd.DataFrame({"other": [1]}), pd.DataFrame({"prediction": []}), pd.DataFrame({"prediction": [None, "bad", -1]})])
def test_rejects_unusable_data(frame):
    with pytest.raises(ValueError):
        clean_predictions(frame)


def test_histograms_share_bins_and_normalize_different_sample_sizes():
    samples = {"Базовая": pd.DataFrame({"prediction": [10, 20]}), "Новая": pd.DataFrame({"prediction": [10, 10, 20, 20]})}
    result = histogram_data(samples, bins=10)
    np.testing.assert_allclose(result.groupby("Выборка")["Доля, %"].sum(), 100)
    base, new = (result[result["Выборка"] == name] for name in samples)
    np.testing.assert_allclose(base[["От", "До", "Доля, %"]], new[["От", "До", "Доля, %"]])
    quantiles = quantile_data(samples)
    assert len(quantiles) == 202
    assert (quantiles.loc[quantiles["Процентиль"] == 50, "Прогноз"] == 15).all()


def test_constant_single_prediction_is_supported():
    frame, rejected = clean_predictions(pd.DataFrame({"prediction": [0]}))
    assert rejected == 0
    assert describe_predictions(frame)["Стандартное отклонение"] == 0
    assert histogram_data({"Базовая": frame})["Объектов"].sum() == 1
    assert (quantile_data({"Базовая": frame})["Прогноз"] == 0).all()
