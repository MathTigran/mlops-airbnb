"""Единая предобработка, оценка и сериализация модели."""
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
TARGET = "price"
NUMERIC = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC + CATEGORICAL


def prepare_data(df):
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют колонки: {sorted(missing)}")
    target = pd.to_numeric(df[TARGET], errors="coerce")
    valid = np.isfinite(target) & (target > 0)
    clean = df.loc[valid].copy()
    if "listing_id" in clean and clean["listing_id"].duplicated().any():
        raise ValueError("Повторные listing_id: требуется разделение по группам объявлений")
    X = clean[FEATURES].copy()
    for name in NUMERIC:
        X[name] = pd.to_numeric(X[name], errors="raise")
    X = X.replace([np.inf, -np.inf], np.nan)
    # object + np.nan обеспечивают одинаковую обработку JSON null и пропусков CSV.
    for name in CATEGORICAL:
        X[name] = X[name].astype(object).where(X[name].notna(), np.nan)
    if len(X) < 10:
        raise ValueError("Для train/test требуется минимум 10 корректных строк")
    return X, target.loc[valid]


def split_data(df):
    X, y = prepare_data(df)
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def build_preprocessor():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])


def build_estimator():
    # log1p уменьшает влияние длинного правого хвоста; predict возвращает исходную шкалу.
    return TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, max_features=0.8,
            random_state=SEED, n_jobs=-1,
        ),
        func=np.log1p, inverse_func=np.expm1,
    )


def build_pipeline():
    return Pipeline([("preprocessor", build_preprocessor()), ("model", build_estimator())])


def evaluate(y_true, prediction):
    return {
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(root_mean_squared_error(y_true, prediction)),
        "r2": float(r2_score(y_true, prediction)),
    }


def save_pipeline(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def load_pipeline(path):
    # Загружаем только собственный артефакт: pickle не предназначен для недоверенных файлов.
    with Path(path).open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, Pipeline):
        raise TypeError("В model.pkl должен находиться sklearn Pipeline")
    return model
