import pickle
import tarfile
from pathlib import Path
from typing import Any

from PIL import Image

from pad_ml_product_mbb.data.common import config, directory, sha, write
from pad_ml_product_mbb.data.ingest import verify

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def run(cfg: dict[str, Any]) -> None:
    archive = Path(cfg["raw_path"])
    verify(archive, cfg["source_md5"])
    root = directory(cfg)
    (root / "images").mkdir(parents=True, exist_ok=True)
    # Open known members only, after official checksum verification.
    with tarfile.open(archive, "r:gz") as tar:
        for split, batches in (
            ("train", [f"data_batch_{i}" for i in range(1, 6)]),
            ("test", ["test_batch"]),
        ):
            records: list[dict[str, Any]] = []
            for batch in batches:
                stream = tar.extractfile(f"cifar-10-batches-py/{batch}")
                if stream is None:
                    raise ValueError(f"Missing batch {batch}")
                data = pickle.load(stream, encoding="bytes")
                pixels = data[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                for pixels_i, label in zip(pixels, data[b"labels"], strict=True):
                    image_id = f"{split}_{len(records):05d}"
                    name = f"images/{image_id}.png"
                    Image.fromarray(pixels_i).save(root / name)
                    records.append(
                        dict(
                            image_id=image_id,
                            file_name=name,
                            label=int(label),
                            label_name=CLASSES[label],
                            sha256=sha(root / name),
                        )
                    )
            target = "train_full" if split == "train" else "test"
            write(root / "annotations" / f"{target}.json", dict(classes=CLASSES, images=records))
    print("Converted 60000 PNGs")


if __name__ == "__main__":
    run(config())
