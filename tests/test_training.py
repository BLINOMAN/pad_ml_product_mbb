from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from pad_ml_product_mbb.modeling.dataset import local_path
from pad_ml_product_mbb.modeling.grid import combinations
from pad_ml_product_mbb.modeling.models import build
from pad_ml_product_mbb.modeling.train import evaluate


def test_grid_has_six_independent_configs(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(dict(train=dict(lr=1, batch_size=1))))
    spec: dict[str, Any] = dict(
        base=str(base), grid={"train.lr": [0.1, 0.2, 0.3], "train.batch_size": [64, 128]}
    )
    configs = combinations(spec)
    assert len(configs) == 6
    configs[0]["train"]["lr"] = 100
    assert configs[1]["train"]["lr"] == 0.1


def test_models_and_metric_denominator() -> None:
    for kind in ("linear", "simple_cnn"):
        model = build(dict(type=kind, params=dict(channels=[8, 16])))
        assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    model = torch.nn.Identity()
    logits = torch.full((3, 10), -10.0)
    logits[:, 0] = 10
    data = TensorDataset(logits, torch.tensor([0, 0, 1]))
    metrics, matrix = evaluate(model, DataLoader(data, batch_size=2))
    assert metrics["accuracy"] == 2 / 3
    assert sum(map(sum, matrix)) == 3


def test_reject_traversal(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError):
        local_path(tmp_path, "../escape")


def test_cache_bound_to_annotation_and_contents(tmp_path: Path) -> None:
    from pad_ml_product_mbb.data.common import sha, write
    from pad_ml_product_mbb.modeling.dataset import cache_valid

    annotation = tmp_path / "annotations/train.json"
    write(annotation, dict(images=[]))
    cache = tmp_path / "train.npz"
    cache.write_bytes(b"cached-array")
    write(
        tmp_path / "train.cache.json",
        dict(cache_sha256=sha(cache), annotations_sha256=sha(annotation)),
    )
    assert cache_valid(tmp_path, "train")
    cache.write_bytes(b"corrupted")
    assert not cache_valid(tmp_path, "train")
    cache.write_bytes(b"cached-array")
    write(annotation, dict(images=["changed"]))
    assert not cache_valid(tmp_path, "train")
