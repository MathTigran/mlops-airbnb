# ДЗ1 · MLOps: прогноз стоимости жилья Inside Airbnb

Индивидуальный ML-проект: S3 → sklearn Pipeline → model.pkl → FastAPI.
Источник: `s3://mlops26-course-bucket/prepared/train.csv` в Yandex Object Storage.
Задача — регрессия `price` по характеристикам жилья, координатам и району.

## Окружение

Python 3.14 и Docker Compose v2. Команды выполняются из корня репозитория.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Заполните в `.env` переменные `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Также поддерживаются `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `S3_BUCKET`,
`S3_KEY`, `MODEL_PATH`. Ключи выдаёт преподаватель; они не хранятся в Git.
Файлы `.env`, `secretkeys.py`, данные и артефакты исключены из Git и Docker context.
Предварительно скачивать CSV вручную не требуется.

## Разработка

Части ДЗ добавляются через отдельные feature-ветки и Pull Request в main.
Полные инструкции запуска и результаты проверки добавляются вместе с реализацией.

## Ноутбуки

Откройте `.ipynb` в VS Code с расширением Jupyter и выберите `.venv/bin/python`.
Выполняйте ячейки сверху вниз; каждый ноутбук сам читает данные из S3.

- `01_read_data.ipynb` — чтение S3, создание `data/train.csv` и проверка fallback.
- `01_training.ipynb` — анализ пропусков, train/test, преобразования, модель и baseline.
- `02_pipeline.ipynb` — единый Pipeline, сохранение и загрузка `artifacts/model.pkl`.

Без редактора ноутбуки можно выполнить с чистыми ядрами:

```bash
python scripts/run_notebooks.py 01_read_data.ipynb 01_training.ipynb 02_pipeline.ipynb
```

Внутри Pipeline используется ColumnTransformer: медиана для числовых пропусков,
мода и OneHotEncoder для категорий. Неизвестные категории допустимы.
Модель — RandomForestRegressor с 200 деревьями, min_samples_leaf=2,
max_features=0.8 и seed=42, обёрнутый в TransformedTargetRegressor(log1p/expm1).
Возвращаемый прогноз — в исходной шкале цены. Масштабирование деревьям не нужно.
Обучаемые преобразования fit выполняют только на train.

## Batch-обучение

```bash
python -m src.train
# Необязательная резервная копия при сбое S3:
python -m src.train --local-path data/train.csv
# Только контейнер обучения:
docker compose up --build train
```

Скрипт читает S3, делит данные 80/20, обучает Pipeline, выводит MAE/RMSE/R²
модели и медианного baseline, записывает `model.pkl` и `metrics.json`.
Локально артефакты лежат в `artifacts/`; в Docker — в `/models` общего named volume.
`metrics.json` содержит размер выборок, seed, версию sklearn и SHA-256 данных.
Без `--local-path` ошибка S3 прерывает обучение, чтобы не использовать незаметно
устаревшую локальную копию. Ошибки разбора CSV никогда не скрываются fallback.
