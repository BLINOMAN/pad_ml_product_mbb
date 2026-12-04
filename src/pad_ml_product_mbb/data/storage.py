import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv


class Storage:
    def __init__(self) -> None:
        load_dotenv()
        self.bucket = os.environ["S3_BUCKET"]
        self.client: Any = boto3.client(
            "s3",
            endpoint_url=os.environ["S3_ENDPOINT_URL"],
            aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            config=Config(
                s3={"addressing_style": "path"},
                max_pool_connections=32,
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return False
            raise

    def ensure_new(self, prefix: str) -> None:
        result = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix + "/", MaxKeys=1)
        if result.get("KeyCount", 0):
            raise ValueError(f"Version already exists: {prefix}. Choose a NEW version.")

    def put(self, path: Path, key: str) -> None:
        with path.open("rb") as body:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=body, IfNoneMatch="*")

    def download(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        self.client.download_file(self.bucket, key, str(temporary))
        temporary.replace(path)

    def upload_tree(self, root: Path, prefix: str, workers: int) -> None:
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "manifest.json")

        def upload(path: Path) -> None:
            self.put(path, f"{prefix}/{path.relative_to(root).as_posix()}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(upload, files))
        self.put(root / "manifest.json", f"{prefix}/manifest.json")
