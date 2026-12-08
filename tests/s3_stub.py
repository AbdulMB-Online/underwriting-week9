"""Stub S3 client for unit tests: no network and no AWS account."""

import io
from typing import Any

from botocore.exceptions import ClientError


class StubS3:
    """The two S3 calls `underwriting.storage` makes, backed by a dict keyed by (bucket, key)."""

    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None) -> None:
        self.objects = dict(objects or {})
        self.content_types: dict[tuple[str, str], str] = {}
        self.fail_with: Exception | None = None

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if self.fail_with is not None:
            raise self.fail_with
        if (Bucket, Key) not in self.objects:
            # What S3 answers for a missing key when the caller has no s3:ListBucket.
            raise ClientError(
                {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}}, "GetObject"
            )
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.objects[(Bucket, Key)] = Body
        self.content_types[(Bucket, Key)] = ContentType
