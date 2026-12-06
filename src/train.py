"""Batch entrypoint: python -m src.train."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import sklearn
from sklearn.dummy import DummyRegressor

from src.data import load_source
from src.model import SEED, build_pipeline, evaluate, save_pipeline, split_data


def train(local_path=None, model_path=None):
    df = load_source(local_path)
    X_train, X_test, y_train, y_test = split_data(df)
    model = build_pipeline()
    model.fit(X_train, y_train)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    metrics = {
        "model": evaluate(y_test, model.predict(X_test)),
        "baseline_median": evaluate(y_test, baseline.predict(X_test)),
        "rows_source": len(df), "rows_train": len(X_train), "rows_test": len(X_test),
        "rows_dropped": len(df) - len(X_train) - len(X_test),
        "random_state": SEED, "sklearn_version": sklearn.__version__,
        "data_sha256": hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(),
    }
    path = Path(model_path or os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(model, path)
    path.with_name("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Pipeline сохранён: {path}")
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-path", help="Необязательный запасной CSV при ошибке S3")
    parser.add_argument("--model-path", help="Путь артефакта (по умолчанию MODEL_PATH)")
    args = parser.parse_args()
    train(args.local_path, args.model_path)
