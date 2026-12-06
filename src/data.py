"""Чтение лондонских объявлений из S3 и разбиение по датам снимков."""

import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from dotenv import load_dotenv

DEFAULT_BUCKET = "mlops26-course-bucket"
DEFAULT_KEY = "prepared/listings.csv"
RANDOM_STATE = 42
TARGET = "price"
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SNAPSHOT_DATES = pd.to_datetime(["2026-03-21", "2026-06-19", "2026-09-17"])


@dataclass(frozen=True)
class S3Settings:
    bucket: str
    key: str
    endpoint_url: str | None
    region: str
    unsigned: bool

    @classmethod
    def from_env(cls) -> Self:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")

        uri_value = os.getenv("S3_URI")
        bucket = os.getenv("S3_BUCKET")
        key = os.getenv("S3_KEY")
        if uri_value:
            uri = urlsplit(uri_value)
            bucket, key = uri.netloc, uri.path.removeprefix("/")
            if uri.scheme != "s3" or not bucket or not key or uri.query or uri.fragment:
                raise ValueError("S3_URI должен иметь формат s3://bucket/key")
        elif bool(bucket) != bool(key):
            raise ValueError("Укажите S3_BUCKET и S3_KEY вместе")

        mode = (os.getenv("S3_UNSIGNED") or "false").strip().lower()
        if mode not in {"true", "false"}:
            raise ValueError("S3_UNSIGNED должен быть true или false")

        endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
        return cls(
            bucket=bucket or DEFAULT_BUCKET,
            key=key or DEFAULT_KEY,
            endpoint_url=endpoint or None,
            region=os.getenv("AWS_DEFAULT_REGION") or "ru-central1",
            unsigned=mode == "true",
        )


def load_rentals(settings: S3Settings) -> pd.DataFrame:
    config = Config(
        signature_version=UNSIGNED if settings.unsigned else "s3v4",
        s3={"addressing_style": "path" if settings.endpoint_url else "auto"},
        connect_timeout=10,
        read_timeout=60,
        retries={"mode": "standard", "total_max_attempts": 3},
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
                body,
                usecols=[*FEATURES, "listing_id", "snapshot_date", TARGET],
                dtype={"listing_id": "string"},
                parse_dates=["snapshot_date"],
            ).drop_duplicates(ignore_index=True)

    if data.empty or data[["listing_id", "snapshot_date", TARGET]].isna().any().any():
        raise ValueError("В CSV нужны объявления с идентификатором, датой и ценой")
    if not np.isfinite(data[TARGET]).all() or data[TARGET].le(0).any():
        raise ValueError("Цена в CSV должна быть положительным конечным числом")
    if data.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("В CSV есть разные записи об одном объявлении на одну дату")
    return data


def split_rentals(data: pd.DataFrame):
    if not data["snapshot_date"].isin(SNAPSHOT_DATES).all():
        raise ValueError("В CSV есть даты, которые не входят в три учебных снимка")

    train, validation, test = (
        data.loc[data["snapshot_date"].eq(date)] for date in SNAPSHOT_DATES
    )
    if train.empty or validation.empty or test.empty:
        raise ValueError("Каждый из трёх снимков должен содержать объявления")
    return train, validation, test
