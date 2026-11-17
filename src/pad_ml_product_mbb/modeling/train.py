import argparse
import csv
import os
import random
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from pad_ml_product_mbb.data.common import commit, read, write
from pad_ml_product_mbb.data.storage import Storage
from pad_ml_product_mbb.modeling.dataset import dataset, prepare
from pad_ml_product_mbb.modeling.models import build


def flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        else:
            result[name] = str(item) if isinstance(item, list) or item is None else item
    return result


def evaluate(
    model: nn.Module, loader: DataLoader[Any]
) -> tuple[dict[str, float], list[list[int]]]:
    model.eval()
    truth: list[int] = []
    predicted: list[int] = []
    total = 0.0
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            total += float(nn.functional.cross_entropy(logits, y, reduction="sum"))
            truth.extend(y.tolist())
            predicted.extend(logits.argmax(1).tolist())
    metrics = dict(
        loss=total / len(truth),
        accuracy=float(np.mean(np.array(truth) == predicted)),
        macro_f1=float(
            f1_score(truth, predicted, labels=list(range(10)), average="macro", zero_division=0)
        ),
    )
    matrix: list[list[int]] = confusion_matrix(truth, predicted, labels=list(range(10))).tolist()
    return metrics, matrix


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["train"]["threads"])
    torch.use_deterministic_algorithms(True)
    root = prepare(cfg)
    train = dataset(root, "train", cfg["data"]["max_train_samples"], seed)
    val = dataset(root, "val", None, seed)
    test = dataset(root, "test", None, seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=cfg["train"]["batch_size"], shuffle=True, generator=generator
    )
    val_loader = DataLoader(val, batch_size=256)
    test_loader = DataLoader(test, batch_size=256)
    model = build(cfg["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    output = Path("reports/runs") / cfg["run_name"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    store = Storage()
    target = f"models/{cfg['experiment_name']}/{cfg['run_name']}"
    store.ensure_new(target)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(cfg["experiment_name"])
    with mlflow.start_run(run_name=cfg["run_name"]) as active:
        mlflow.log_params(flatten(cfg))
        mlflow.log_params(
            dict(
                git_commit=commit(),
                actual_train_samples=len(train),
                data_git_commit=read(root / "manifest.json")["git_commit"],
            )
        )
        mlflow.log_artifact(str(output / "config.yaml"))
        best_loss = float("inf")
        best_epoch = 0
        started = time.perf_counter()
        for epoch in range(1, cfg["train"]["epochs"] + 1):
            model.train()
            for x, y in train_loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x), y)
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
            metrics, _ = evaluate(model, val_loader)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()}, step=epoch)
            print(f"{cfg['run_name']} epoch={epoch}: {metrics}", flush=True)
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                best_epoch = epoch
                torch.save(model.state_dict(), output / "model.pt")
        elapsed = time.perf_counter() - started
        model.load_state_dict(
            torch.load(output / "model.pt", map_location="cpu", weights_only=True)
        )
        best_val, matrix = evaluate(model, val_loader)
        # Test is evaluated exactly once, after checkpoint selection based only on val loss.
        final_test, _ = evaluate(model, test_loader)
        result = dict(
            run_name=cfg["run_name"],
            model_type=cfg["model"]["type"],
            val=best_val,
            test=final_test,
            best_epoch=best_epoch,
            training_seconds=elapsed,
            git_commit=commit(),
            run_id=active.info.run_id,
            lr=cfg["train"]["lr"],
            batch_size=cfg["train"]["batch_size"],
            train_samples=len(train),
            data_version=cfg["data"]["s3_path"],
        )
        write(output / "metrics.json", result)
        write(
            output / "val_confusion_matrix.json",
            dict(
                classes=read(root / "annotations/val.json")["classes"],
                rows="true",
                columns="predicted",
                matrix=matrix,
            ),
        )
        classes = read(root / "annotations/val.json")["classes"]
        with (output / "val_confusion_matrix.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true / predicted", *classes])
            writer.writerows([[name, *row] for name, row in zip(classes, matrix, strict=True)])
        mlflow.log_metrics({f"best_val_{k}": v for k, v in best_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in final_test.items()})
        mlflow.log_metrics(dict(training_seconds=elapsed, best_epoch=best_epoch))
        mlflow.log_artifacts(str(output))
        for name in ("model.pt", "config.yaml", "metrics.json"):
            store.put(output / name, f"{target}/{name}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text()))
