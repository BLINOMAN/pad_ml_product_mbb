from typing import Any

import numpy as np
from PIL import Image

from pad_ml_product_mbb.data.common import config, directory, read, write


def run(cfg: dict[str, Any]) -> None:
    root = directory(cfg)
    records = read(root / "annotations/train.json")["images"]
    total = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)
    count = 0
    for record in records:
        with Image.open(root / record["file_name"]) as image:
            pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255.0
        total += pixels.sum(axis=0)
        squared += (pixels**2).sum(axis=0)
        count += len(pixels)
    mean = total / count
    std = np.sqrt(np.maximum(squared / count - mean**2, 0))
    write(
        root / "stats.json",
        dict(
            mean=mean.tolist(), std=std.tolist(), scale=255, split="train", num_images=len(records)
        ),
    )


if __name__ == "__main__":
    run(config())
