"""Однократное обучение модели из S3."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path

from rental_ml.artifacts import save_pipeline
from rental_ml.data import TARGET, S3Settings, load_rentals, split_rentals
from rental_ml.model import evaluate_models, select_model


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
    train, validation, test = split_rentals(data)
    print(
        f"Train rows: {len(train)}, validation: {len(validation)}, test: {len(test)}",
        flush=True,
    )
    winner, pipelines, validation_scores = select_model(train, validation)
    metrics = {
        "selected_model": winner,
        "validation": validation_scores,
        "test": evaluate_models(pipelines, train[TARGET], test),
    }
    print(json.dumps(metrics, sort_keys=True, allow_nan=False), flush=True)
    save_pipeline(pipelines[winner], args.model_path)
    print(f"Saved {args.model_path}", flush=True)


if __name__ == "__main__":
    main()
