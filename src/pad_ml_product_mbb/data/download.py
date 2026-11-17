from pathlib import Path
from typing import Any

from pad_ml_product_mbb.data.common import config
from pad_ml_product_mbb.data.ingest import verify
from pad_ml_product_mbb.data.storage import Storage


def run(cfg: dict[str, Any]) -> None:
    path = Path(cfg["raw_path"])
    Storage().download(cfg["raw_key"], path)
    verify(path, cfg["source_md5"])


if __name__ == "__main__":
    run(config())
