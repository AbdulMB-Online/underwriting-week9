"""Read and write text at a location: `s3://BUCKET/KEY` uses S3, anything else is a local path.

The AWS run and the on-prem run share this module unchanged; only the locations differ.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import boto3
from botocore.exceptions import BotoCoreError, ClientError

if TYPE_CHECKING:
    from mypy_boto3_s3.client import S3Client

_S3_PREFIX = "s3://"
_DENIED = {"AccessDenied", "403"}


class StorageError(Exception):
    """A location could not be read or written."""


def is_s3(location: str) -> bool:
    return location.startswith(_S3_PREFIX)


def join(folder: str, name: str) -> str:
    """`name` inside `folder`, for a local folder or an `s3://BUCKET/PREFIX/` one."""
    return f"{folder.rstrip('/')}/{name}"


def s3_client(region: str | None = None) -> "S3Client":
    """An S3 client on the default AWS credential chain (the task role on ECS)."""
    return boto3.client("s3", region_name=region)


def _split(location: str) -> tuple[str, str]:
    bucket, _, key = location.removeprefix(_S3_PREFIX).partition("/")
    if not bucket or not key:
        raise StorageError(f"{location!r} is not of the form s3://BUCKET/KEY")
    return bucket, key


def read_text(location: str, *, s3: "S3Client | None" = None) -> str:
    try:
        if not is_s3(location):
            return Path(location).read_text(encoding="utf-8")
        bucket, key = _split(location)
        body: bytes = (s3 or s3_client()).get_object(Bucket=bucket, Key=key)["Body"].read()
        return body.decode("utf-8")
    except ClientError as exc:
        hint = ""
        if exc.response.get("Error", {}).get("Code") in _DENIED:
            # The role has no s3:ListBucket on purpose, so S3 reports a missing key as denied.
            hint = " (a wrong file name also shows up as AccessDenied: check the key)"
        raise StorageError(f"cannot read {location}: {exc}{hint}") from exc
    except (BotoCoreError, OSError, UnicodeDecodeError) as exc:
        raise StorageError(f"cannot read {location}: {exc}") from exc


def write_text(
    location: str,
    text: str,
    *,
    s3: "S3Client | None" = None,
    content_type: str = "application/json",
) -> None:
    """Write `text` to `location`. Local parent folders are created; an S3 object is replaced."""
    try:
        if not is_s3(location):
            path = Path(location)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        bucket, key = _split(location)
        (s3 or s3_client()).put_object(
            Bucket=bucket, Key=key, Body=text.encode("utf-8"), ContentType=content_type
        )
    except (BotoCoreError, ClientError, OSError) as exc:
        raise StorageError(f"cannot write {location}: {exc}") from exc
