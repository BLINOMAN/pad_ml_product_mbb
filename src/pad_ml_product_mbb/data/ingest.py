import hashlib
import urllib.request
from pathlib import Path
from typing import Any

from pad_ml_product_mbb.data.common import config
from pad_ml_product_mbb.data.storage import Storage


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if actual != expected:
        raise ValueError("Official CIFAR-10 checksum mismatch; refusing to open pickle")


def run(cfg: dict[str, Any]) -> None:
    store = Storage()
    if store.exists(cfg["raw_key"]):
        print("Raw archive already exists; no download or upload")
        return
    path = Path(cfg["raw_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        urllib.request.urlretrieve(cfg["source_url"], temporary)
        verify(temporary, cfg["source_md5"])
        temporary.replace(path)
    verify(path, cfg["source_md5"])
    store.put(path, cfg["raw_key"])
    print("Uploaded immutable raw archive")


if __name__ == "__main__":
    run(config())
