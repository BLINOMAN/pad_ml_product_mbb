import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return Path(__file__).with_name("demo.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/examples")
def examples() -> list[str]:
    return sorted(p.name for p in Path(os.environ["EXAMPLES_DIR"]).glob("*.png"))[:5]


@app.get("/examples/{name}")
def example(name: str) -> FileResponse:
    root = Path(os.environ["EXAMPLES_DIR"])
    if name not in examples():
        raise HTTPException(404, "Example not found")
    return FileResponse(root / name)


@app.post("/predict")
async def predict(file: UploadFile) -> dict[str, Any]:
    body = await file.read(10 * 1024 * 1024 + 1)
    if not body or len(body) > 10 * 1024 * 1024:
        raise HTTPException(422, "Выберите PNG или JPEG размером до 10 МБ")
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(
                os.environ["API_URL"] + "/predict",
                files={"file": (file.filename or "image.png", body, file.content_type)},
            )
            response.raise_for_status()
            result: dict[str, Any] = response.json()
            return result
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            422 if exc.response.status_code < 500 else 503,
            "Не удалось обработать картинку. Проверьте файл и доступность модели.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Сервис модели недоступен. Попробуйте позже.") from exc
