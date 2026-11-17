import hashlib
import shutil
import ssl
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pad_ml_product_mbb.data.common import config
from pad_ml_product_mbb.data.storage import Storage


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if actual != expected:
        raise ValueError("Official CIFAR-10 checksum mismatch; refusing to open pickle")


def download_archive(url: str, path: Path, workers: int) -> None:
    with urllib.request.urlopen(
        urllib.request.Request(url, method="HEAD"), timeout=60
    ) as response:
        url = response.geturl()
        size = int(response.headers.get("Content-Length", 0))
        ranges = response.headers.get("Accept-Ranges") == "bytes"
    if not ranges or not size or workers <= 1:
        urllib.request.urlretrieve(url, path)
        return
    context = ssl.create_default_context()
    chunk_size = (size + workers - 1) // workers
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:

        def chunk(index: int) -> Path:
            start = index * chunk_size
            end = min(size - 1, start + chunk_size - 1)
            target = Path(temporary) / str(index)
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with (
                urllib.request.urlopen(request, timeout=120, context=context) as response,
                target.open("wb") as out,
            ):
                if response.status != 206:
                    raise ValueError("Server did not honor range download")
                shutil.copyfileobj(response, out)
            if target.stat().st_size != end - start + 1:
                raise ValueError("Incomplete archive download")
            return target

        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(chunk, range(workers)))
        with path.open("wb") as out:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, out)


def run(cfg: dict[str, Any]) -> None:
    store = Storage()
    if store.exists(cfg["raw_key"]):
        print("Raw archive already exists; no download or upload")
        return
    path = Path(cfg["raw_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        download_archive(cfg["source_url"], temporary, cfg.get("download_workers", 4))
        verify(temporary, cfg["source_md5"])
        temporary.replace(path)
    verify(path, cfg["source_md5"])
    store.put(path, cfg["raw_key"])
    print("Uploaded immutable raw archive")


if __name__ == "__main__":
    run(config())
