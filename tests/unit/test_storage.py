"""`storage`: one read and one write that work on a local path or an `s3://` location.

S3 is a stub client: no network and no AWS account.
"""

from pathlib import Path

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from tests.s3_stub import StubS3
from underwriting import storage
from underwriting.storage import StorageError


def test_only_an_s3_uri_is_treated_as_s3() -> None:
    assert storage.is_s3("s3://bucket/risk_inputs/a.json")
    assert not storage.is_s3("data/risk_inputs/a.json")
    assert not storage.is_s3("/abs/s3/a.json")


@pytest.mark.parametrize(
    ("folder", "expected"),
    [
        ("risk_results/", "risk_results/a.json"),
        ("risk_results", "risk_results/a.json"),
        ("s3://bucket/risk_results/", "s3://bucket/risk_results/a.json"),
    ],
)
def test_join_puts_a_name_in_a_folder_with_or_without_a_trailing_slash(
    folder: str, expected: str
) -> None:
    assert storage.join(folder, "a.json") == expected


def test_local_text_round_trips_and_missing_folders_are_created(tmp_path: Path) -> None:
    location = str(tmp_path / "risk_results" / "nested" / "a.json")

    storage.write_text(location, '{"score": 920, "note": "café"}')

    assert storage.read_text(location) == '{"score": 920, "note": "café"}'


def test_a_missing_local_file_is_a_storage_error_naming_the_location(tmp_path: Path) -> None:
    location = str(tmp_path / "nope.json")

    with pytest.raises(StorageError, match="cannot read .*nope.json"):
        storage.read_text(location)


def test_a_local_write_that_fails_is_a_storage_error(tmp_path: Path) -> None:
    (tmp_path / "taken").write_text("a file, not a folder")

    with pytest.raises(StorageError, match="cannot write"):
        storage.write_text(str(tmp_path / "taken" / "a.json"), "{}")


def test_s3_read_fetches_the_object_named_by_the_uri() -> None:
    s3 = StubS3({("bucket", "risk_inputs/APP-1.json"): '{"note": "café"}'.encode()})

    assert storage.read_text("s3://bucket/risk_inputs/APP-1.json", s3=s3) == '{"note": "café"}'


def test_s3_write_puts_utf8_json_at_the_key_named_by_the_uri() -> None:
    s3 = StubS3()

    storage.write_text("s3://bucket/risk_results/APP-1.json", '{"note": "café"}', s3=s3)

    assert s3.objects == {("bucket", "risk_results/APP-1.json"): '{"note": "café"}'.encode()}
    assert s3.content_types[("bucket", "risk_results/APP-1.json")] == "application/json"


def test_a_denied_s3_read_says_the_file_name_may_be_wrong() -> None:
    # Least privilege: no list permission, so a typo in the key looks like a permission error.
    with pytest.raises(StorageError, match="AccessDenied.*wrong file name"):
        storage.read_text("s3://bucket/risk_inputs/typo.json", s3=StubS3())


def test_other_s3_read_failures_are_storage_errors_without_the_file_name_hint() -> None:
    s3 = StubS3()
    s3.fail_with = ClientError({"Error": {"Code": "NoSuchBucket", "Message": "gone"}}, "GetObject")

    with pytest.raises(StorageError, match="NoSuchBucket") as caught:
        storage.read_text("s3://bucket/risk_inputs/a.json", s3=s3)

    assert "wrong file name" not in str(caught.value)


def test_an_unreachable_s3_endpoint_is_a_storage_error_on_read_and_write() -> None:
    s3 = StubS3()
    s3.fail_with = EndpointConnectionError(endpoint_url="https://s3.us-east-1.amazonaws.com")

    with pytest.raises(StorageError, match="cannot read"):
        storage.read_text("s3://bucket/risk_inputs/a.json", s3=s3)
    with pytest.raises(StorageError, match="cannot write"):
        storage.write_text("s3://bucket/risk_results/a.json", "{}", s3=s3)


def test_a_denied_s3_write_is_a_storage_error() -> None:
    s3 = StubS3()
    s3.fail_with = ClientError({"Error": {"Code": "AccessDenied", "Message": "no"}}, "PutObject")

    with pytest.raises(StorageError, match="cannot write s3://bucket/risk_results/a.json"):
        storage.write_text("s3://bucket/risk_results/a.json", "{}", s3=s3)


@pytest.mark.parametrize("location", ["s3://bucket", "s3://bucket/", "s3:///key.json"])
def test_an_s3_uri_without_a_bucket_or_key_is_rejected(location: str) -> None:
    with pytest.raises(StorageError, match="s3://BUCKET/KEY"):
        storage.read_text(location, s3=StubS3())
    with pytest.raises(StorageError, match="s3://BUCKET/KEY"):
        storage.write_text(location, "{}", s3=StubS3())


def test_s3_client_is_built_for_the_given_region() -> None:
    # Building a client makes no call and needs no credentials.
    assert storage.s3_client("us-east-2").meta.region_name == "us-east-2"


def test_without_a_client_one_is_built_on_the_default_credential_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3 = StubS3({("bucket", "in.json"): b"{}"})
    monkeypatch.setattr(storage, "s3_client", lambda: s3)

    storage.write_text("s3://bucket/out.json", storage.read_text("s3://bucket/in.json"))

    assert s3.objects[("bucket", "out.json")] == b"{}"
