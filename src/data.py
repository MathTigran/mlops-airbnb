"""Чтение S3 без сохранения ключей в исходниках."""
import os
from contextlib import closing

import boto3
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()


def s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 2}),
    )


def read_s3_csv(bucket, key):
    response = s3_client().get_object(Bucket=bucket, Key=key)
    with closing(response["Body"]) as body:
        return pd.read_csv(body)


def read_data(bucket, key, local_path=None):
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as exc:
        if local_path is None:
            raise
        print(f"{type(exc).__name__}: переход к локальному файлу {local_path}")
        return pd.read_csv(local_path)


def load_source(local_path=None):
    return read_data(
        os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        os.getenv("S3_KEY", "prepared/train.csv"),
        local_path,
    )
