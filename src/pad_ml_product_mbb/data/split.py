from typing import Any

from sklearn.model_selection import train_test_split

from pad_ml_product_mbb.data.common import config, directory, read, write


def run(cfg: dict[str, Any]) -> None:
    root = directory(cfg)
    full = read(root / "annotations/train_full.json")
    records = full["images"]
    train, val = train_test_split(
        records,
        test_size=cfg["val_size"],
        random_state=cfg["seed"],
        stratify=[r["label"] for r in records],
    )
    for name, items in (("train", train), ("val", val)):
        write(
            root / f"annotations/{name}.json",
            dict(classes=full["classes"], images=sorted(items, key=lambda r: r["image_id"])),
        )


if __name__ == "__main__":
    run(config())
