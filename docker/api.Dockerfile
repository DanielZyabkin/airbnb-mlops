FROM python:3.12-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/models/model.pkl

COPY requirements/model.txt requirements/api.txt ./requirements/
COPY rental_ml/__init__.py rental_ml/artifacts.py rental_ml/api.py ./rental_ml/
RUN python -m pip install --no-cache-dir --no-compile -r requirements/api.txt

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "rental_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
