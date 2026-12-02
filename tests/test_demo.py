from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from pad_ml_product_mbb.serving import demo


def test_demo_upload_error_and_examples(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EXAMPLES_DIR", str(tmp_path))
    monkeypatch.setenv("API_URL", "http://api:8080")
    (tmp_path / "frog.png").write_bytes(b"example")
    client = TestClient(demo.app)
    assert client.get("/").status_code == 200
    assert client.get("/examples").json() == ["frog.png"]
    assert client.get("/examples/missing.png").status_code == 404
    assert client.post("/predict", files={"file": ("empty.png", b"")}).status_code == 422


def test_demo_unavailable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_URL", "http://api:8080")

    async def unavailable(*args: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.AsyncClient, "post", unavailable)
    result = TestClient(demo.app).post("/predict", files={"file": ("x.png", b"image")})
    assert result.status_code == 503
    assert "недоступен" in result.json()["detail"]
