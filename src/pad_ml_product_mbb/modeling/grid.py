import argparse
import copy
import itertools
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from pad_ml_product_mbb.data.common import read, write


def combinations(spec: dict[str, Any]) -> list[dict[str, Any]]:
    base = yaml.safe_load(Path(spec["base"]).read_text())
    configs = []
    for values in itertools.product(*spec["grid"].values()):
        cfg = copy.deepcopy(base)
        for key, value in zip(spec["grid"], values, strict=True):
            parts = key.split(".")
            target = cfg
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        configs.append(cfg)
    return configs


def run(path: Path) -> None:
    spec = yaml.safe_load(path.read_text())
    configs = [yaml.safe_load(Path(spec["baseline"]).read_text()), *combinations(spec)]
    # Dataset preparation is outside the 15-minute experiment budget.
    subprocess.run(
        [
            "docker",
            "compose",
            "run",
            "--rm",
            "trainer",
            "python",
            "-m",
            "pad_ml_product_mbb.modeling.dataset",
            "--config",
            spec["base"],
        ],
        check=True,
    )
    started = time.monotonic()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    results = []
    for index, cfg in enumerate(configs):
        cfg["run_name"] = (
            f"{stamp}-{index:02d}-{cfg['model']['type']}-"
            f"lr{cfg['train']['lr']}-bs{cfg['train']['batch_size']}-s{cfg['seed']}"
        )
        generated = Path("configs/generated") / f"{cfg['run_name']}.yaml"
        generated.parent.mkdir(parents=True, exist_ok=True)
        generated.write_text(yaml.safe_dump(cfg))
        remaining = spec["budget_seconds"] - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Experiment budget exhausted")
        container_name = f"pad-exp-{stamp.lower()}-{index}"
        command = [
            "docker",
            "compose",
            "run",
            "--rm",
            "--name",
            container_name,
            "trainer",
            "python",
            "-m",
            "pad_ml_product_mbb.modeling.train",
            "--config",
            generated.as_posix(),
        ]
        try:
            subprocess.run(command, check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "stop", "-t", "1", container_name], check=False)
            raise
        results.append(read(Path("reports/runs") / cfg["run_name"] / "metrics.json"))
        write(Path("reports/latest_results.json"), results)
    selected = min(results[1:], key=lambda r: r["val"]["loss"])
    write(
        Path("reports/selection.json"),
        dict(
            criterion="minimum val loss; test ignored",
            selected=selected,
            wall_seconds=time.monotonic() - started,
        ),
    )
    lines = [
        "| Run | LR | Batch | Best epoch | Val loss | Val acc | Val F1 | "
        "Test loss | Test acc | Test F1 | Train s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in [results[0], *sorted(results[1:], key=lambda r: r["val"]["loss"])]:
        lines.append(
            f"| {result['run_name']} | {result['lr']} | {result['batch_size']} | "
            f"{result['best_epoch']} | {result['val']['loss']:.4f} | "
            f"{result['val']['accuracy']:.4f} | {result['val']['macro_f1']:.4f} | "
            f"{result['test']['loss']:.4f} | {result['test']['accuracy']:.4f} | "
            f"{result['test']['macro_f1']:.4f} | {result['training_seconds']:.1f} |"
        )
    Path("reports/experiments.md").write_text("\n".join(lines) + "\n")
    print(f"Selected by val loss: {selected['run_name']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grid.yaml")
    args = parser.parse_args()
    run(Path(args.config))
