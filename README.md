# ДЗ1 и ДЗ2 · MLOps: прогноз стоимости жилья Inside Airbnb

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

## Полный запуск: обучение → API

После настройки `.env` выполните:

```bash
docker compose up --build
```

Сначала `train` обучает модель и завершается с кодом 0. Только после этого
`api` загружает `/models/model.pkl`: порядок задан через
`depends_on: condition: service_completed_successfully`. API получает тот же
volume только для чтения; S3-ключи ему не передаются. Обучения внутри API нет.

В другом терминале:

```bash
curl --fail http://localhost:8000/health
curl --fail http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request.json
```

Пример тела запроса:

```json
{
  "instances": [{
    "latitude": 51.51412,
    "longitude": -0.17681,
    "accommodates": 5,
    "bathrooms": 1,
    "bedrooms": 3,
    "beds": 3,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }]
}
```

Ответ проверенного Docker-запуска: `{"predictions":[249.65228131542545]}`.
Прогноз соответствует исходной шкале `price`; валюта в схеме CSV не указана.
Допускается от 1 до 1000 объектов. Обязательны `latitude`, `longitude`,
`accommodates`; остальные признаки можно опустить или передать как `null`.
Лишние поля, недопустимые координаты и отрицательные характеристики дают HTTP 422.
Интерактивная документация: <http://localhost:8000/docs>.

```bash
# Фоновый запуск:
docker compose up --build -d
# Статус: train Exited (0), api healthy:
docker compose ps -a
docker compose logs train
# Метрики и наличие артефакта в общем volume:
docker compose exec api ls -lh /models
docker compose exec api cat /models/metrics.json
# Остановка с сохранением модели:
docker compose down
# Полный сброс, включая модель:
docker compose down -v
```

API можно запустить без Docker после `python -m src.train`:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

При отсутствии `model.pkl` API завершает запуск с ошибкой. После переобучения
уже работающий API нужно перезапустить, чтобы он загрузил новую модель:

```bash
docker compose run --rm train
docker compose restart api
```

## Данные и качество

Проверенный CSV: 5724 уникальных объявления, 13 столбцов, снимок 2026-03-21.
Цель — `price`; `listing_id` и `snapshot_date` исключены. Числовые признаки:
latitude, longitude, accommodates, bathrooms, bedrooms, beds, minimum_nights.
Категории: neighbourhood_cleansed, property_type, room_type.
В исходных данных пропущены 6 bathrooms, 7 bedrooms, 21 beds и 1 minimum_nights.

Train/test: 4579/1145 строк, test_size=0.2, random_state=42. Некорректные цели
(NaN, бесконечность, цена ≤ 0) удаляются с учётом количества в метриках;
в проверенной выборке таких строк нет. Повторные listing_id вызывают ошибку:
для нескольких снимков одного объявления потребуется групповое разделение.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| Медиана train | 133.75 | 324.77 | -0.0397 |
| Pipeline, macOS | 80.26 | 268.70 | 0.2883 |
| Pipeline, Docker Linux | 80.27 | 268.93 | 0.2871 |

Метрики получены 06.12.2026. SHA-256 канонического CSV, прочитанного pandas:
`ddbc25d403141ff042ea796cdda7074824d7587a1732212f06890b5fced66afd`.
Версии основных зависимостей закреплены в requirements; оба образа используют
один файл. Возможны небольшие различия между ОС/численными библиотеками.
Проверка pickle выполняется с численным допуском, поскольку порядок
многопоточного суммирования может менять последние разряды результата.

MAE примерно на 40% ниже медианного baseline. Редкие цены до 23686 увеличивают
RMSE, а log1p может занижать дорогие объекты. Это учебная модель: случайный holdout
не доказывает качество на будущих датах или в других городах. Гиперпараметры
фиксированы заранее; test не использовался для выбора модели.

## Проверка ДЗ1

Все три ноутбука выполнены с чистыми ядрами, результаты сохранены в Git.
Дополнительная локальная проверка использует артефакты после запуска ноутбуков:

```bash
python -m scripts.check_homework
```

Проверяются совпадение прогнозов после pickle, API через TestClient, обработка
пропусков и новых категорий, некорректные запросы, отсутствие модели при старте,
fallback S3 и сохранение ошибок CSV. Эта проверка не обращается к S3 и не обучает
модель. Для воспроизведения нужны `data/train.csv` из `01_read_data.ipynb` и
`artifacts/model.pkl` из `02_pipeline.ipynb` или `python -m src.train`.

Сквозной запуск `docker compose up --build -d` проверен: train — Exited (0),
API — healthy, реальный POST /predict возвращает HTTP 200 и числовой прогноз.

## Структура и соответствие заданию

| Требование ДЗ1 | Файлы / результат |
|---|---|
| Репозиторий, README, секреты, PR — 5 баллов | README.md, .gitignore, .env.example, отдельные feature-ветки |
| Обучение — 5 баллов | 01_training.ipynb, src/data.py; S3, split, преобразования, метрики |
| Pipeline — 10 баллов | 02_pipeline.ipynb, src/model.py; ColumnTransformer, pickle, predict без fit |
| Docker Batch — 10 баллов | src/train.py, Dockerfile.train, compose.yaml: train и model_data |
| Docker API — 10 баллов | src/api.py, Dockerfile.api, compose.yaml: api и depends_on |

Дополнительно: `01_read_data.ipynb` — выполненный шаблон семинара;
`examples/request.json` — готовый запрос;
`scripts/run_notebooks.py` — последовательное выполнение ноутбуков;
`scripts/check_homework.py` — проверки ДЗ1;
`requirements-dev.txt` — зависимости ноутбуков и проверки.

История частей: [обучение №1](https://github.com/MathTigran/mlops-airbnb/pull/1),
[Pipeline №2](https://github.com/MathTigran/mlops-airbnb/pull/2),
[Docker Batch №3](https://github.com/MathTigran/mlops-airbnb/pull/3),
[Docker API №4](https://github.com/MathTigran/mlops-airbnb/pull/4).
Каждая часть разработана в отдельной ветке от актуального main и добавлена через PR.

Для сдачи ДЗ1 отправляется ссылка на репозиторий. Репозиторий открыт для проверки. Проверяющему также
нужны учебные S3-ключи; вручную скачивать данные не требуется. model.pkl создаётся
при запуске и не хранится в Git. ДЗ2 описано ниже. Дополнительное задание не выполняется.


## ДЗ2: MLflow

```bash
source .venv/bin/activate
pip install -r requirements-hw2.txt
python scripts/run_notebooks.py 03_mlflow.ipynb
```

`03_mlflow.ipynb` запускает два эксперимента на одном train/test: 80 деревьев
с min_samples_leaf=1, max_features=1.0 и 200 деревьев с min_samples_leaf=2,
max_features=0.8. MLflow логирует гиперпараметры, MAE/RMSE/R² и полный Pipeline
в `pipeline/model.pkl`. В конце — таблица `mlflow.search_runs` и проверка
загрузки артефакта без повторного обучения. Выполненный ноутбук хранит результаты.

MLflow-сервер не нужен: используется локальный SQLite `mlflow.db`, артефакты
попадают в `mlruns/`. Они исключены из Git. Каждый запуск ноутбука создаёт
новую серию из двух run; таблица показывает только текущую серию. Данные читаются
из S3, при ошибке доступа допускается `data/train.csv` из ноутбука ДЗ1.
Сравнение описательное, автоматического выбора модели по test нет.

## ДЗ2: pytest

```bash
pip install -r requirements-test.txt
pytest
```

Тесты используют 20 синтетических строк и лес из 5 деревьев. Они не требуют
реального S3, `.env`, `data/train.csv`, готового `model.pkl` или Docker API.
Вызовы S3 подменяются mock; создание реального boto3-клиента запрещено фикстурой.
Проверяются чтение CSV и fallback, подготовка и разделение данных, пропуски и
неизвестные категории, число прогнозов, pickle round-trip и POST /predict через
FastAPI TestClient. Загрузка Pipeline и работа API проверяются с запрещённым fit.

## ДЗ2: GitHub Actions

[![Tests](https://github.com/MathTigran/mlops-airbnb/actions/workflows/tests.yml/badge.svg)](https://github.com/MathTigran/mlops-airbnb/actions/workflows/tests.yml)

`.github/workflows/tests.yml` запускается при каждом `push` и `pull_request`.
В чистом Ubuntu-окружении устанавливаются Python 3.14 и `requirements-test.txt`,
затем выполняются `pip check` и `pytest`. S3-секреты, Docker, MLflow-сервер,
полное обучение и скачивание учебного датасета не требуются.
Результаты доступны во вкладке [Actions](https://github.com/MathTigran/mlops-airbnb/actions/workflows/tests.yml).

## ДЗ2: Streamlit — анализ результатов инференса

```bash
pip install -r requirements-hw2.txt
streamlit run app.py
```

Откройте <http://localhost:8501>. Приложение работает локально без S3, API,
обученной модели и MLflow. Сначала открывается демо на двух готовых CSV из
`examples/`; их можно скачать в интерфейсе. В режиме «Загрузить свои CSV»
загрузите базовую и новую выборки (можно начать с одной).

Формат: CSV UTF-8 с разделителем-запятой, заголовком и колонкой `prediction`;
если колонка называется иначе, выберите её в интерфейсе. Необязательная `y_true`
содержит истинную цену. До 10 МБ на файл. Пример:

```csv
prediction,y_true
120.50,130
175.25,180
```

Приложение показывает:

- число исходных и принятых строк, среднее, медиану, стандартное отклонение, min/max и P90;
- гистограмму на общих интервалах с долями в процентах для выборок разного размера;
- график квантилей для сравнения базовой и новой выборок;
- разницу средних, первые строки и MAE/RMSE при наличии `y_true`.

Пропуски, нечисловые, бесконечные и отрицательные прогнозы исключаются с видимым
счётчиком. Пустые файлы и отсутствие пригодных значений отображаются как ошибки
в интерфейсе. Невалидные `y_true` исключаются только из расчёта метрик качества.
Статистических гипотез, доверительных интервалов и дополнительного задания нет.

Демонстрационные `baseline_predictions.csv` (200 строк) и
`new_predictions.csv` (240 строк) полностью синтетические: обе колонки
создаются генератором случайных чисел с seed=42. Они не содержат записей из
учебного S3, прогнозов на его объектах или истинных цен. Разные распределения
заданы только для наглядной демонстрации интерфейса; демо-метрики не являются
оценкой обученной модели. Реальные метрики модели смотрите в ноутбуках.

Пересоздать демонстрационные CSV без ключей, данных и обучения:

```bash
python -m scripts.export_demo_predictions
```

Тесты `tests/test_monitoring.py` и `tests/test_streamlit.py` проверяют
очистку CSV, нормировку гистограмм, демо, загрузку файлов и два графика через
Streamlit AppTest. Они входят в обычный `pytest` и GitHub Actions.

## Сдача ДЗ2

| Требование | Реализация |
|---|---|
| MLflow — 10 баллов | 03_mlflow.ipynb: два выполненных run, параметры, метрики, артефакты и сравнение |
| Тесты — 10 баллов | tests/test_data.py, test_pipeline.py, test_api.py; pytest без внешних сервисов |
| CI — 10 баллов | .github/workflows/tests.yml: push, pull_request, успешные запуски GitHub Actions |
| Streamlit — 10 баллов | app.py, src/monitoring.py, готовые CSV; загрузка, статистики и два графика |

Части оформлены отдельными Pull Request:
[MLflow №5](https://github.com/MathTigran/mlops-airbnb/pull/5),
[тесты №6](https://github.com/MathTigran/mlops-airbnb/pull/6),
[CI №7](https://github.com/MathTigran/mlops-airbnb/pull/7),
[Streamlit №8](https://github.com/MathTigran/mlops-airbnb/pull/8).

Для сдачи отправьте только ссылку на открытый репозиторий:
<https://github.com/MathTigran/mlops-airbnb>.
Дополнительное задание не выполнялось. Для проверки тестов и интерфейса ключи
не нужны; повторное обучение на S3 требует учебных ключей из инструкции ДЗ1.

Проверка 18.12.2026: `pytest` — 28 passed; MLflow-ноутбук полностью выполнен,
два run завершились FINISHED; Streamlit AppTest проверяет демо и загрузку CSV,
локальный сервер отвечает `ok` на `/_stcore/health`. Успешные CI-запуски
доступны в Actions. ДЗ1 сохраняет прежние команды Docker Compose.
