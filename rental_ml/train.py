"""Однократное обучение модели из S3."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path

from threadpoolctl import threadpool_limits

from rental_ml.artifacts import save_pipeline
from rental_ml.data import S3Settings, load_rentals, split_rentals
from rental_ml.model import build_pipeline, evaluate


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=os.getenv("MODEL_PATH", "artifacts/model.pkl"),
    )
    args = parser.parse_args()

    settings = S3Settings.from_env()
    print(f"Reading s3://{settings.bucket}/{settings.key}", flush=True)
    data = load_rentals(settings)
    X_train, X_test, y_train, y_test = split_rentals(data)
    print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}", flush=True)
    with threadpool_limits(limits=2, user_api="openmp"):
        pipeline = build_pipeline().fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

    metrics = evaluate(y_train, y_test, predictions)
    print(json.dumps(metrics, sort_keys=True, allow_nan=False), flush=True)
    save_pipeline(pipeline, args.model_path)
    print(f"Saved {args.model_path}", flush=True)


if __name__ == "__main__":
    main()
