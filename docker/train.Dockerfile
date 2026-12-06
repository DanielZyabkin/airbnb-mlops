FROM python:3.12-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/models/model.pkl

COPY requirements/model.txt requirements/train.txt ./requirements/
COPY rental_ml/__init__.py rental_ml/artifacts.py rental_ml/data.py rental_ml/model.py rental_ml/train.py ./rental_ml/
RUN python -m pip install --no-cache-dir --no-compile -r requirements/train.txt

CMD ["python", "-m", "rental_ml.train"]
