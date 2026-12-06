"""Чтение исходной таблицы из S3 и подготовка выборок."""

import os
from contextlib import closing
from dataclasses import dataclass
from typing import Self
from urllib.parse import urlsplit

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from sklearn.model_selection import GroupShuffleSplit

DEFAULT_S3_URI = (
    "s3://sagemaker-sample-files/datasets/tabular/brazil_houses/"
    "kaggle_brazil_houses_rental_data.csv"
)
RANDOM_STATE = 42
TARGET = "rent amount (R$)"
NUMERIC_FEATURES = ["area", "rooms", "bathroom", "parking_spaces", "floor"]
CATEGORICAL_FEATURES = ["city", "pets_allowed", "furnished"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SOURCE_COLUMNS = {
    "parking spaces": "parking_spaces",
    "animal": "pets_allowed",
    "furniture": "furnished",
}


@dataclass(frozen=True)
class S3Settings:
    bucket: str
    key: str
    endpoint_url: str | None
    region: str
    unsigned: bool

    @classmethod
    def from_env(cls) -> Self:
        uri = urlsplit(os.getenv("S3_URI") or DEFAULT_S3_URI)
        key = uri.path.removeprefix("/")
        if uri.scheme != "s3" or not uri.netloc or not key or uri.query or uri.fragment:
            raise ValueError("S3_URI должен иметь формат s3://bucket/key")

        mode = os.getenv("S3_UNSIGNED", "true").strip().lower()
        if mode not in {"true", "false"}:
            raise ValueError("S3_UNSIGNED должен быть true или false")

        return cls(
            bucket=uri.netloc,
            key=key,
            endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
            region=os.getenv("AWS_DEFAULT_REGION") or "us-east-1",
            unsigned=mode == "true",
        )


def load_rentals(settings: S3Settings) -> pd.DataFrame:
    config = Config(
        signature_version=UNSIGNED if settings.unsigned else "s3v4",
        s3={"addressing_style": "path" if settings.endpoint_url else "auto"},
    )
    source_columns = (set(FEATURES) - set(SOURCE_COLUMNS.values())) | set(
        SOURCE_COLUMNS
    )
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.endpoint_url,
        region_name=settings.region,
        config=config,
    )
    with closing(s3) as client:
        obj = client.get_object(Bucket=settings.bucket, Key=settings.key)
        with closing(obj["Body"]) as body:
            data = pd.read_csv(
                body, usecols=source_columns | {TARGET}, na_values={"floor": ["-"]}
            ).rename(columns=SOURCE_COLUMNS)

    data["pets_allowed"] = data["pets_allowed"].map({"acept": True, "not acept": False})
    data["furnished"] = data["furnished"].map({"furnished": True, "not furnished": False})
    data = data[data[TARGET].gt(0) & data["area"].gt(0)]
    return data[[*FEATURES, TARGET]].drop_duplicates().reset_index(drop=True)


def split_rentals(data: pd.DataFrame):
    features = data[FEATURES]
    target = data[TARGET]
    # Повторяющиеся комбинации признаков целиком попадают в одну выборку.
    groups = pd.util.hash_pandas_object(features, index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train, test = next(split.split(features, target, groups=groups))
    return features.iloc[train], features.iloc[test], target.iloc[train], target.iloc[test]
