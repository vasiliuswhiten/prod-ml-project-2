"""Скачивает веса модели из S3 перед стартом API."""
import os
import sys
import time

import boto3

bucket = os.environ["S3_BUCKET"]
key = os.environ["S3_MODEL_KEY"]
dst = os.getenv("MODEL_PATH", "/models/model.joblib")

if os.path.exists(dst) and os.path.getsize(dst) > 0:
    print("model already present:", dst)
    sys.exit(0)
os.makedirs(os.path.dirname(dst), exist_ok=True)
s3 = boto3.client("s3", endpoint_url=os.getenv("AWS_ENDPOINT_URL") or None)
for attempt in range(10):
    try:
        s3.download_file(bucket, key, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        print(f"downloaded s3://{bucket}/{key} -> {dst}")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"download attempt {attempt + 1} failed: {e}", file=sys.stderr)
        time.sleep(min(2 ** attempt, 20))
sys.exit(1)
