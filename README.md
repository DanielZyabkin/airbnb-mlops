# Прогноз цены Airbnb в Лондоне

Проект предсказывает цену за ночь в фунтах стерлингов (GBP) по характеристикам
лондонских объявлений Airbnb. Для прогноза используются координаты, район,
тип жилья и комнаты, вместимость, число ванных, спален и кроватей, а также
минимальное число ночей.

## Данные и модель

Датасет содержит три снимка лондонских объявлений Airbnb за 2026 год.
Подготовленный CSV хранится в Yandex Object Storage по адресу
`s3://mlops26-course-bucket/prepared/listings.csv`.
Обучение читает объект напрямую через `boto3.get_object` и передаёт
поток в pandas. Целевая переменная — `price`.

Каждый снимок имеет свою роль.

| Дата снимка | Выборка | Строки |
| --- | --- | ---: |
| 21 марта 2026 | Обучение | 5 724 |
| 19 июня 2026 | Валидация | 6 846 |
| 17 сентября 2026 | Итоговая оценка | 6 621 |

После удаления точных дублей признаки и цена разделяются. Идентификатор
объявления и дата снимка не подаются модели. Внутри sklearn Pipeline
`ColumnTransformer` передаёт числовые признаки как есть, а пропуски
в категориальных столбцах заменяет строкой-маркером. `CatBoostRegressor`
обрабатывает категории при обучении и умеет работать с пропусками в числах.
Модель использует 800 деревьев глубины 7 и обучается на `log1p(price)`.
`TransformedTargetRegressor` возвращает прогноз в GBP.

Результаты запуска на исходном CSV.

| Метрика | Validation | Test |
| --- | ---: | ---: |
| MAE, GBP | 89,98 | 82,92 |
| RMSE, GBP | 401,40 | 426,17 |
| R² | 0,219 | 0,173 |
| MAE медианного прогноза, GBP | 158,70 | 145,46 |

## Доступ к S3

Скопируйте `.env.example` в `.env`. Docker Compose, локальный скрипт и
ноутбуки используют настройки из этого файла и окружения. Переменные,
заданные в окружении, имеют приоритет.

```sh
cp .env.example .env
```

Укажите `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` с правом чтения
`prepared/listings.csv`. Остальные параметры для учебного бакета уже
заполнены. Файл `.env` исключён из Git и контекста сборки Docker.

| Переменная | Назначение |
| --- | --- |
| `S3_BUCKET`, `S3_KEY` | Бакет и путь к объекту. По умолчанию `mlops26-course-bucket` и `prepared/listings.csv`. |
| `S3_URI` | Альтернативная запись адреса `s3://bucket/key`. При наличии имеет приоритет над `S3_BUCKET` и `S3_KEY`. |
| `S3_ENDPOINT_URL` | Endpoint. По умолчанию `https://storage.yandexcloud.net`. Для AWS S3 укажите пустое значение. |
| `AWS_DEFAULT_REGION` | Регион. По умолчанию `ru-central1`. |
| `S3_UNSIGNED` | По умолчанию `false`. Значение `true` подходит для открытого объекта. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Ключи доступа к приватному объекту. В Compose передаются только сервису обучения. |
| `AWS_SESSION_TOKEN` | Токен для временных ключей, если используется. |
| `APP_PORT` | Порт API на хосте. По умолчанию `8000`. |

## Запуск в Docker

Из корня репозитория с запущенным Docker Engine и Compose v2 выполните:

```sh
docker compose up --build -d --wait
docker compose ps --all
docker compose logs train
```

Сервис `train` читает CSV, обучает Pipeline, выводит метрики и сохраняет
`/models/model.pkl` в именованный том `model-data`. После завершения `train`
с кодом 0 сервис `api` загружает Pipeline из того же тома, подключённого
только для чтения. Команда `docker compose ps --all` показывает
`Exited (0)` для `train` и `healthy` для `api`.

### Проверка API

```sh
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

Фактический ответ на запрос из `request.json`.

```json
{"predicted_nightly_price_gbp": 260.77}
```

Поля `bathrooms`, `bedrooms` и `beds` можно пропустить или передать как
`null`. Интерактивная документация доступна на [localhost:8000/docs](http://localhost:8000/docs).

`docker compose down` останавливает сервисы и оставляет том. Для повторного
обучения можно снова выполнить команду запуска после остановки.

## Запуск ноутбуков и скрипта

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

В Jupyter откройте один из ноутбуков и выполните все ячейки сверху вниз.
Каждый ноутбук самостоятельно читает CSV из S3 и делит данные.

- `notebooks/01_training.ipynb` обучает CatBoost и сравнивает его с медианным прогнозом.
- `notebooks/02_pipeline.ipynb` записывает `artifacts/model.pkl` и проверяет совпадение прогнозов после загрузки.
- `rental_ml/data.py` и `rental_ml/model.py` содержат загрузку, разбиение и сборку Pipeline.
- `rental_ml/train.py` и `rental_ml/api.py` — точки входа контейнеров. Dockerfile находятся в `docker/`.
- `requirements/` содержит зависимости образов, `requirements.txt` добавляет Jupyter.

Для обучения без Jupyter выполните:

```sh
python -m rental_ml.train --model-path artifacts/model.pkl
```
