"""Создать синтетические CSV для интерфейса; исходный S3 не используется."""
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(42)
    Path("examples").mkdir(exist_ok=True)
    for name, count, center, spread in [("baseline", 200, 4.9, 0.45), ("new", 240, 5.05, 0.5)]:
        prediction = rng.lognormal(mean=center, sigma=spread, size=count)
        # Обе колонки искусственные: это демонстрация, а не реальные метрики модели.
        synthetic_target = prediction * rng.lognormal(mean=0, sigma=0.1, size=count)
        frame = pd.DataFrame({"prediction": prediction, "y_true": synthetic_target})
        path = Path("examples") / f"{name}_predictions.csv"
        frame.to_csv(path, index=False, float_format="%.8f")
        print(f"{path}: {count} синтетических строк")


if __name__ == "__main__":
    main()
