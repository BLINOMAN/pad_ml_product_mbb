from pathlib import Path

import numpy as np
from PIL import Image

from pad_ml_product_mbb.data import split, stats
from pad_ml_product_mbb.data.common import read, write
from pad_ml_product_mbb.data.ingest import verify


def test_split_and_train_only_statistics(tmp_path: Path) -> None:
    cfg = dict(output=str(tmp_path), version="v1", val_size=10, seed=42)
    root = tmp_path / "v1"
    records = [
        dict(image_id=f"train_{i:05d}", file_name=f"images/{i}.png", label=i % 10)
        for i in range(100)
    ]
    write(root / "annotations/train_full.json", dict(classes=list(range(10)), images=records))
    split.run(cfg)
    original = (root / "annotations/train.json").read_bytes()
    split.run(cfg)
    assert original == (root / "annotations/train.json").read_bytes()
    train = read(root / "annotations/train.json")["images"]
    val = read(root / "annotations/val.json")["images"]
    assert len(train) == 90 and len(val) == 10
    assert not {r["image_id"] for r in train} & {r["image_id"] for r in val}
    assert {r["label"] for r in val} == set(range(10))
    (root / "images").mkdir()
    for i, record in enumerate(train):
        Image.fromarray(np.full((32, 32, 3), 255 * (i % 2), dtype=np.uint8)).save(
            root / record["file_name"]
        )
    # Val images deliberately absent: statistics must never read them.
    stats.run(cfg)
    result = read(root / "stats.json")
    assert result["mean"] == [0.5] * 3
    assert result["std"] == [0.5] * 3


def test_bad_archive_rejected(tmp_path: Path) -> None:
    import pytest

    path = tmp_path / "bad.tar.gz"
    path.write_bytes(b"not trusted")
    with pytest.raises(ValueError, match="checksum"):
        verify(path, "c58f30108f718f92721af3b95e74349a")
