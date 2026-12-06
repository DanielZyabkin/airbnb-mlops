"""Сохранение и загрузка обученного sklearn Pipeline."""

import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.pipeline import Pipeline


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        with temp_path.open("wb") as stream:
            pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(path)


def load_pipeline(path: Path) -> Pipeline:
    with path.open("rb") as stream:
        pipeline = pickle.load(stream)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"{path} должен содержать sklearn Pipeline")
    return pipeline
