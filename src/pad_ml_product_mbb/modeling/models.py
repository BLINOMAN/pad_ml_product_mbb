from typing import Any

from torch import nn


def build(cfg: dict[str, Any], classes: int = 10) -> nn.Module:
    if cfg["type"] == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, classes))
    if cfg["type"] != "simple_cnn":
        raise ValueError(f"Unknown architecture: {cfg['type']}")
    channels = cfg["params"]["channels"]
    layers: list[nn.Module] = []
    previous = 3
    for width in channels:
        layers.extend([nn.Conv2d(previous, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        previous = width
    layers.extend([nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(previous * 16, classes)])
    return nn.Sequential(*layers)
