import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from pad_ml_product_mbb.data.common import read, sha, write
from pad_ml_product_mbb.data.storage import Storage


def local_path(root: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe dataset path: {name}")
    return root.joinpath(*path.parts)


def cache_valid(root: Path, split: str) -> bool:
    cache = root / f"{split}.npz"
    stamp = root / f"{split}.cache.json"
    if not cache.exists() or not stamp.exists():
        return False
    metadata = read(stamp)
    return bool(
        metadata["annotations_sha256"] == sha(root / f"annotations/{split}.json")
        and metadata["cache_sha256"] == sha(cache)
    )


def prepare(cfg: dict[str, Any]) -> Path:
    prefix = cfg["data"]["s3_path"].rstrip("/")
    root = local_path(Path(cfg["data"]["cache_dir"]), prefix)
    store = Storage()
    # A remotely published manifest is required, including on cache hits.
    store.download(f"{prefix}/manifest.json", root / "manifest.json")
    manifest = read(root / "manifest.json")
    for entry in manifest["files"]:
        path = local_path(root, entry["path"])
        if not path.exists() or sha(path) != entry["sha256"]:
            store.download(f"{prefix}/{entry['path']}", path)
        if sha(path) != entry["sha256"] or path.stat().st_size != entry["size"]:
            raise ValueError(f"Corrupted metadata: {path}")
    missing = [split for split in ("train", "val", "test") if not cache_valid(root, split)]
    if not missing:
        return root
    records = [
        record
        for split in missing
        for record in read(root / f"annotations/{split}.json")["images"]
    ]

    def download(record: dict[str, Any]) -> None:
        path = local_path(root, record["file_name"])
        if path.exists() and sha(path) == record["sha256"]:
            return
        store.download(f"{prefix}/{record['file_name']}", path)
        if sha(path) != record["sha256"]:
            raise ValueError(f"Corrupted PNG: {path}")

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(download, records))
    # Safe, non-pickle cache built only after validating the original PNGs.
    for split in missing:
        cache = root / f"{split}.npz"
        items = read(root / f"annotations/{split}.json")["images"]
        pixels = []
        for item in items:
            with Image.open(root / item["file_name"]) as img:
                pixels.append(np.array(img))
        np.savez(cache, pixels=np.stack(pixels), labels=np.array([x["label"] for x in items]))
        write(
            root / f"{split}.cache.json",
            dict(
                cache_sha256=sha(cache),
                annotations_sha256=sha(root / f"annotations/{split}.json"),
            ),
        )
    return root


def dataset(root: Path, split: str, limit: int | None, seed: int) -> TensorDataset:
    with np.load(root / f"{split}.npz", allow_pickle=False) as data:
        x, y = data["pixels"], data["labels"]
    if limit is not None and limit < len(y):
        selected, _ = train_test_split(
            np.arange(len(y)), train_size=limit, stratify=y, random_state=seed
        )
        x, y = x[selected], y[selected]
    stats = read(root / "stats.json")
    tensor = torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float() / 255
    tensor = (tensor - torch.tensor(stats["mean"]).view(1, 3, 1, 1)) / torch.tensor(
        stats["std"]
    ).view(1, 3, 1, 1)
    return TensorDataset(tensor, torch.from_numpy(y.copy()).long())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    prepare(yaml.safe_load(Path(args.config).read_text()))
