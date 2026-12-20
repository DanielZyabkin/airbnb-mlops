from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.artifacts import load_pipeline, save_pipeline
from src.data import FEATURES, TARGET, SNAPSHOT_DATES, S3Settings, load_rentals, split_rentals
from src.model import build_random_forest_pipeline
from src.sample import sample_listings


def test_csv_roundtrip():
    rows = sample_listings(4)
    csv = pd.concat([rows, rows.iloc[:1]]).to_csv(index=False)
    settings = S3Settings("test", "file.csv", None, "us-east-1", True)
    with patch("src.data.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": BytesIO(csv.encode())}
        parts = split_rentals(load_rentals(settings))
        client.return_value.get_object.assert_called_once_with(Bucket="test", Key="file.csv")
    for part, date in zip(parts, SNAPSHOT_DATES, strict=True):
        assert len(part) == 4
        assert part.snapshot_date.eq(date).all()


def test_missing_snapshot():
    with pytest.raises(ValueError, match="снимков"):
        split_rentals(sample_listings(2).iloc[:-2])


@pytest.fixture
def fitted():
    march, _, test = split_rentals(sample_listings(10))
    pipe = build_random_forest_pipeline()
    pipe.set_params(regressor__regressor__n_estimators=4)
    return pipe.fit(march[FEATURES], march[TARGET]), test[FEATURES]


def test_unknown_district_and_missing_beds(fitted):
    pipe, frame = fitted
    changed = frame.assign(beds=np.nan, neighbourhood_cleansed="Hackney")
    transformed = pipe.named_steps["preprocess"].transform(changed)
    assert np.isfinite(transformed).all()
    assert pipe.predict(changed).shape == (len(frame),)


def test_saved_prices(fitted, tmp_path):
    pipe, frame = fitted
    path = tmp_path / "model.pkl"
    save_pipeline(pipe, path)
    np.testing.assert_allclose(load_pipeline(path).predict(frame), pipe.predict(frame))


def test_price_endpoint(fitted, tmp_path, monkeypatch):
    pipe, frame = fitted
    path = tmp_path / "model.pkl"
    save_pipeline(pipe, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    payload = frame.iloc[0].to_dict()
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        expected = round(float(pipe.predict(frame.iloc[:1])[0]), 2)
        assert response.json() == {"predicted_nightly_price_gbp": expected}
        invalid = dict(payload, accommodates=0)
        assert client.post("/predict", json=invalid).status_code == 422
