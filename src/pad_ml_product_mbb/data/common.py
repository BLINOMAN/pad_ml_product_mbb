import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commit() -> str:
    return (
        os.getenv("GIT_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    )


def config() -> dict[str, Any]:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.json")
    parser.add_argument("--version")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--val-size", type=int)
    args = parser.parse_args()
    result: dict[str, Any] = read(Path(args.config))
    for key in ("version", "seed", "val_size"):
        if getattr(args, key) is not None:
            result[key] = getattr(args, key)
    if not result["version"].replace("-", "").replace("_", "").isalnum():
        raise ValueError("Version must contain letters, digits, dash or underscore")
    return result


def directory(cfg: dict[str, Any]) -> Path:
    return Path(cfg["output"]) / str(cfg["version"])


def prefix(cfg: dict[str, Any]) -> str:
    return f"processed/cifar10/{cfg['version']}"
