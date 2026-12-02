import argparse
import os
import platform
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.metrics import f1_score

from pad_ml_product_mbb.data.common import read, sha, write
from pad_ml_product_mbb.data.storage import Storage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["verify", "load"])
    parser.add_argument("--config", default="configs/serving.json")
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8080"))
    parser.add_argument("--loss-tolerance", type=float, default=1e-4)
    parser.add_argument("--accuracy-tolerance", type=float, default=1e-4)
    parser.add_argument("--f1-tolerance", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 5, 10])
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfg = read(Path(args.config))
    assets = Path(cfg["assets"])
    store = Storage()
    records = read(assets / "annotations/test.json")["images"]
    root = Path(cfg["cache"])

    def fetch(item: dict[str, Any]) -> Path:
        path = root / str(item["file_name"])
        if not path.exists() or sha(path) != item["sha256"]:
            store.download(f"{cfg['data_prefix']}/{item['file_name']}", path)
        if sha(path) != item["sha256"]:
            raise ValueError("Test image hash mismatch")
        return path

    with ThreadPoolExecutor(max_workers=16) as pool:
        paths = list(pool.map(fetch, records))
    if args.mode == "verify":
        truth, predictions, losses = [], [], []
        with httpx.Client(timeout=15) as client:
            for item, path in zip(records, paths, strict=True):
                response = client.post(
                    args.url + "/predict",
                    files={"file": (path.name, path.read_bytes(), "image/png")},
                )
                response.raise_for_status()
                probs = response.json()["probabilities"]
                truth.append(item["label"])
                predictions.append(int(np.argmax(probs)))
                losses.append(-np.log(max(probs[item["label"]], 1e-15)))
        actual = dict(
            loss=float(np.mean(losses)),
            accuracy=float(np.mean(np.array(truth) == predictions)),
            macro_f1=float(f1_score(truth, predictions, average="macro")),
        )
        store.download(cfg["model_prefix"] + "/metrics.json", assets / "metrics.json")
        expected = read(assets / "metrics.json")["test"]
        tolerances = dict(
            loss=args.loss_tolerance, accuracy=args.accuracy_tolerance, macro_f1=args.f1_tolerance
        )
        lines = ["| Metric | Training | Service | Difference |", "|---|---:|---:|---:|"]
        passed = True
        for key in actual:
            delta = abs(actual[key] - expected[key])
            lines.append(f"| {key} | {expected[key]:.8f} | {actual[key]:.8f} | {delta:.8f} |")
            passed &= delta <= tolerances[key]
        report = "\n".join(lines) + "\n"
        Path("reports/verify.md").write_text(report)
        write(
            Path("reports/verify.json"),
            dict(expected=expected, actual=actual, passed=passed, count=len(truth)),
        )
        print(report)
        if not passed:
            raise SystemExit(1)
    else:
        if args.requests < 1000 or min(args.workers) < 1:
            raise ValueError("At least 1000 requests and positive workers required")
        rows = []
        raw = []
        for workers in args.workers:

            def worker(indices: list[int], workers: int = workers) -> list[dict[str, Any]]:
                measurements = []
                with httpx.Client(timeout=15) as client:
                    for index in indices:
                        path = paths[index]
                        started = time.perf_counter()
                        ok = False
                        try:
                            response = client.post(
                                args.url + "/predict",
                                files={"file": (path.name, path.read_bytes(), "image/png")},
                            )
                            ok = response.status_code == 200
                        except httpx.HTTPError:
                            pass
                        measurements.append(
                            dict(workers=workers, ms=(time.perf_counter() - started) * 1000, ok=ok)
                        )
                return measurements

            rng = random.Random(args.seed)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                warmup = [rng.randrange(len(paths)) for _ in range(args.warmup)]
                list(pool.map(worker, [warmup[i::workers] for i in range(workers)]))
                indices = [rng.randrange(len(paths)) for _ in range(args.requests)]
                started = time.perf_counter()
                samples = [
                    m
                    for group in pool.map(worker, [indices[i::workers] for i in range(workers)])
                    for m in group
                ]
                duration = time.perf_counter() - started
            raw.extend(samples)
            successful = [m["ms"] for m in samples if m["ok"]]
            values = np.percentile(successful, [50, 90, 95]) if successful else [float("nan")] * 3
            rows.append(
                f"| {workers} | {len(samples)} | {len(samples) - len(successful)} "
                f"| {len(successful) / duration:.2f} | {np.mean(successful):.2f} | "
                f"{values[0]:.2f} | {values[1]:.2f} | {values[2]:.2f} |"
            )
        write(Path("reports/load_raw.json"), dict(samples=raw, arguments=vars(args)))
        report = (
            "| Workers | Requests | Errors | RPS | Mean ms | Median ms | p90 "
            "ms | p95 ms |\n|---|---|---|---|---|---|---|---|\n"
        ) + "\n".join(rows)
        report += (
            f"\n\nClient: {platform.platform()}, CPU {platform.processor()}, "
            f"logical cores {os.cpu_count()}.\n"
        )
        report += (
            "Service: Triton 25.11, 2 CPU instances, queue delay 500 us. "
            "Client and service on same host.\n"
        )
        report += (
            "\nCompare RPS and p95 across rows: increasing concurrency can "
            "improve batching, while CPU saturation and queuing increase "
            "latency. The measured saturation point must be interpreted from "
            "this table; no hardware-independent limit is assumed.\n"
        )
        Path("reports/load_test.md").write_text(report)
        print(report)


if __name__ == "__main__":
    main()
