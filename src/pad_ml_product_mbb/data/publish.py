from typing import Any

from pad_ml_product_mbb.data.common import commit, config, directory, prefix, read, sha, write
from pad_ml_product_mbb.data.storage import Storage


def run(cfg: dict[str, Any]) -> None:
    store = Storage()
    target = prefix(cfg)
    store.ensure_new(target)
    root = directory(cfg)
    files = [f"annotations/{s}.json" for s in ("train", "val", "test")] + ["stats.json"]
    manifest = dict(
        counts={
            s: len(read(root / f"annotations/{s}.json")["images"])
            for s in ("train", "val", "test")
        },
        files=[dict(path=f, size=(root / f).stat().st_size, sha256=sha(root / f)) for f in files],
        parameters=dict(val_size=cfg["val_size"], seed=cfg["seed"]),
        git_commit=commit(),
        version=cfg["version"],
        source_md5=cfg["source_md5"],
    )
    write(root / "manifest.json", manifest)
    # Conditional reservation prevents two publishers from writing the same version.
    store.put(root / "manifest.json", target + "/_reservation.json")
    # train_full is an intermediate file, not part of the published dataset.
    intermediate = root / "annotations/train_full.json"
    if intermediate.exists():
        intermediate.rename(root.parent / f"{cfg['version']}-train_full.json")
    store.upload_tree(root, target, cfg["workers"])
    print(f"Published {target}; manifest is the completion marker")


if __name__ == "__main__":
    run(config())
