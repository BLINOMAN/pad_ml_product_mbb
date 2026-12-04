from pathlib import Path

import pytest
from botocore.stub import ANY, Stubber

from pad_ml_product_mbb.data.storage import Storage


def test_conditional_put_and_existing_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://localhost:9000")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "test")
    store = Storage()
    with Stubber(store.client) as stub:
        path = tmp_path / "archive"
        path.write_bytes(b"raw bytes")
        stub.add_response(
            "put_object", {}, dict(Bucket="test", Key="raw/archive", Body=ANY, IfNoneMatch="*")
        )
        store.put(path, "raw/archive")
        stub.add_response(
            "list_objects_v2",
            dict(KeyCount=1),
            dict(Bucket="test", Prefix="processed/v1/", MaxKeys=1),
        )
        with pytest.raises(ValueError, match="already exists"):
            store.ensure_new("processed/v1")
        stub.add_client_error(
            "head_object",
            service_error_code="AccessDenied",
            http_status_code=403,
            expected_params=dict(Bucket="test", Key="raw/archive"),
        )
        from botocore.exceptions import ClientError

        with pytest.raises(ClientError):
            store.exists("raw/archive")
        stub.assert_no_pending_responses()
