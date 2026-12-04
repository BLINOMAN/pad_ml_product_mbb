import io
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from pad_ml_product_mbb.data.common import read


def preprocess(content: bytes, stats: dict[str, Any]) -> Any:
    with Image.open(io.BytesIO(content)) as image:
        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Only PNG and JPEG are supported")
        pixels = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255
    return (
        (pixels - np.array(stats["mean"], dtype=np.float32))
        / np.array(stats["std"], dtype=np.float32)
    ).transpose(2, 0, 1)[None]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.stats = read(Path(os.environ["STATS_PATH"]))
    app.state.classes = read(Path(os.environ["CLASSES_PATH"]))
    async with httpx.AsyncClient(base_url=os.environ["TRITON_URL"], timeout=10) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


def model_path() -> str:
    return f"/v2/models/{os.environ['MODEL_NAME']}/versions/1"


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        response = await app.state.client.get(model_path() + "/ready")
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Model service unavailable") from exc
    return {"status": "ready"}


@app.post("/predict")
async def predict(file: UploadFile) -> dict[str, Any]:
    content = await file.read(10 * 1024 * 1024 + 1)
    if not content or len(content) > 10 * 1024 * 1024:
        raise HTTPException(413 if content else 422, "Empty image or file larger than 10 MB")
    try:
        tensor = preprocess(content, app.state.stats)
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Upload a valid PNG or JPEG image") from exc
    try:
        response = await app.state.client.post(
            model_path() + "/infer",
            json={
                "inputs": [
                    {
                        "name": "input",
                        "shape": list(tensor.shape),
                        "datatype": "FP32",
                        "data": tensor.ravel().tolist(),
                    }
                ],
                "outputs": [{"name": "logits"}],
            },
        )
        response.raise_for_status()
        logits = np.array(response.json()["outputs"][0]["data"], dtype=np.float64)
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise HTTPException(503, "Prediction service unavailable; try again later") from exc
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    index = int(probabilities.argmax())
    return dict(
        class_id=index,
        class_name=app.state.classes[index],
        probabilities=probabilities.tolist(),
        classes=app.state.classes,
        model_name=os.environ["MODEL_NAME"],
        model_version="1",
    )
