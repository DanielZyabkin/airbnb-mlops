# Прогноз месячной аренды жилья

Проект предсказывает месячную арендную плату за жильё в пяти бразильских
городах. На вход подаются город, площадь, число комнат, ванных и парковочных
мест, этаж, наличие мебели и возможность проживания с животными. Прогноз
выражается в бразильских реалах (BRL).

## Данные и модель

Используется датасет Brazil Houses из [публичного бакета AWS S3][aws-data].
Цель — столбец `rent amount (R$)`. Модель не использует общую стоимость,
страховку и сопутствующие платежи. Общая стоимость включает арендную плату,
а страховка зависит от неё.

CSV читается через `boto3.get_object` при каждом обучении. После удаления точных
дублей данные делятся на train и test в пропорции около 80/20.
Строки с одинаковыми признаками попадают в одну выборку. Внутри sklearn Pipeline
`ColumnTransformer` передаёт числовые значения как есть, а
`OrdinalEncoder` кодирует категориальные столбцы по train.
`HistGradientBoostingRegressor` обрабатывает категориальные признаки и
пропуски, например неизвестный этаж или город, отсутствовавший в train.

Результаты при фиксированном разбиении (8 225 строк в train, 2 040 в test).

| Метрика на test | Значение |
| --- | ---: |
| MAE, BRL в месяц | 1 323,59 |
| RMSE, BRL в месяц | 2 165,27 |
| R² | 0,582 |
| MAE прогноза по медиане train, BRL в месяц | 2 303,15 |

## Запуск в Docker

Из корня репозитория с запущенным Docker Engine и Compose v2 выполните:

```sh
docker compose up --build -d --wait
docker compose ps --all
docker compose logs train
```

Публичный источник доступен без ключей. Сервис `train` скачивает CSV,
обучает Pipeline, выводит метрики и сохраняет `/models/model.pkl`
в именованный том `model-data`. После завершения `train` с кодом 0
сервис `api` загружает Pipeline из того же тома, подключённого только
для чтения. `docker compose ps --all` показывает `Exited (0)` для `train`
и `healthy` для `api`.

### Проверка API

```sh
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

`POST /predict` принимает один объект. Поле `floor` можно пропустить или
передать как `null`. В ответе `predicted_monthly_rent_brl` содержит
прогноз месячной аренды. Ответ на запрос из `request.json`:

```json
{"predicted_monthly_rent_brl": 1987.65}
```

Интерактивная документация доступна
на [localhost:8000/docs](http://localhost:8000/docs).

`docker compose down` останавливает сервисы и оставляет том. Для
повторного обучения можно снова выполнить команду запуска после остановки.

### Настройки S3

При необходимости скопируйте `.env.example` в `.env`. Docker Compose
прочитает настройки из этого файла или из переменных окружения.

| Переменная | Назначение |
| --- | --- |
| `S3_URI` | Адрес CSV в формате `s3://bucket/key`. По умолчанию используется публичный датасет. |
| `S3_ENDPOINT_URL` | HTTPS endpoint S3-совместимого сервиса. Для AWS S3 оставьте пустым. |
| `S3_UNSIGNED` | `true` для публичного чтения, `false` для запросов с подписью. |
| `AWS_DEFAULT_REGION` | Регион клиента, по умолчанию `us-east-1`. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Ключи для приватного бакета. Передаются только сервису обучения через окружение. |
| `AWS_SESSION_TOKEN` | Токен для временных ключей, если используется. |
| `APP_PORT` | Порт API на хосте, по умолчанию `8000`. |

Для приватного источника используйте CSV со схемой Brazil Houses, укажите
`S3_UNSIGNED=false` и передайте ключи через окружение или локальный
`.env`. Файл `.env` исключён из Git и контекста сборки Docker.

## Запуск ноутбуков и скрипта

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

В Jupyter откройте один из ноутбуков и выполните все ячейки сверху вниз.
Каждый ноутбук самостоятельно читает источник и делит данные. При работе
с приватным бакетом экспортируйте переменные S3 перед запуском Jupyter
или скрипта.

- `notebooks/01_training.ipynb` загружает данные, обучает регрессию и сравнивает её с медианой train.
- `notebooks/02_pipeline.ipynb` обучает единый Pipeline, записывает `artifacts/model.pkl` и проверяет совпадение прогнозов после загрузки.
- `rental_ml/data.py` и `rental_ml/model.py` содержат загрузку, разбиение и сборку модели.
- `rental_ml/train.py` и `rental_ml/api.py` — точки входа для контейнеров. Их Dockerfile находятся в `docker/`.
- `requirements/` содержит зависимости образов, `requirements.txt` добавляет Jupyter для локального запуска.

Для обучения без Jupyter выполните:

```sh
python -m rental_ml.train --model-path artifacts/model.pkl
```

[aws-data]: https://docs.aws.amazon.com/hands-on/latest/machine-learning-tutorial-prepare-data-with-minimal-code/machine-learning-tutorial-prepare-data-with-minimal-code.html
