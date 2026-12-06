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
