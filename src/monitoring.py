"""Подготовка загруженных прогнозов и описательное сравнение выборок."""
import numpy as np
import pandas as pd


def clean_predictions(frame, column="prediction"):
    if column not in frame.columns:
        raise ValueError(f"Нет колонки {column!r}. Выберите столбец с прогнозом.")
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = np.isfinite(values) & (values >= 0)
    if not valid.any():
        raise ValueError("В выбранной колонке нет конечных неотрицательных прогнозов цены.")
    result = pd.DataFrame({"prediction": values.loc[valid].astype(float)})
    if "y_true" in frame.columns and column != "y_true":
        result["y_true"] = pd.to_numeric(frame.loc[valid, "y_true"], errors="coerce")
    return result.reset_index(drop=True), int((~valid).sum())


def describe_predictions(frame):
    values = frame["prediction"]
    return {
        "Объектов": len(values), "Среднее": values.mean(), "Медиана": values.median(),
        "Стандартное отклонение": values.std(ddof=0), "Минимум": values.min(),
        "P90": values.quantile(0.9), "Максимум": values.max(),
    }


def histogram_data(samples, bins=30):
    """Общие границы и доли, чтобы сравнивать выборки разных размеров."""
    combined = np.concatenate([frame["prediction"].to_numpy() for frame in samples.values()])
    edges = np.histogram_bin_edges(combined, bins=bins)
    rows = []
    for name, frame in samples.items():
        counts, _ = np.histogram(frame["prediction"], bins=edges)
        rows.extend({"Выборка": name, "От": float(left), "До": float(right),
                     "Доля, %": float(count / len(frame) * 100), "Объектов": int(count)}
                    for left, right, count in zip(edges[:-1], edges[1:], counts))
    return pd.DataFrame(rows)


def quantile_data(samples):
    percentiles = np.linspace(0, 100, 101)
    return pd.concat([
        pd.DataFrame({"Выборка": name, "Процентиль": percentiles,
                      "Прогноз": np.quantile(frame["prediction"], percentiles / 100)})
        for name, frame in samples.items()
    ], ignore_index=True)
