FROM python:3.12-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    MODEL_PATH=/models/model.pkl

COPY requirements/model.txt requirements/api.txt ./requirements/
RUN python -m pip install --no-cache-dir -r requirements/api.txt

COPY rental_ml/__init__.py rental_ml/artifacts.py rental_ml/api.py ./rental_ml/
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "rental_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
