import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

from pad_ml_product_mbb.data.common import read, sha, write
from pad_ml_product_mbb.data.storage import Storage
from pad_ml_product_mbb.modeling.models import build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/serving.json")
    cfg = read(Path(parser.parse_args().config))
    store = Storage()
    assets = Path(cfg["assets"])
    for name in ("model.pt", "config.yaml", "metrics.json"):
        store.download(f"{cfg['model_prefix']}/{name}", assets / name)
    training = yaml.safe_load((assets / "config.yaml").read_text())
    if training["data"]["s3_path"].rstrip("/") != cfg["data_prefix"]:
        raise ValueError("Training and serving dataset versions differ")
    store.download(f"{cfg['data_prefix']}/manifest.json", assets / "manifest.json")
    manifest = read(assets / "manifest.json")
    for name in ("stats.json", "annotations/test.json"):
        store.download(f"{cfg['data_prefix']}/{name}", assets / name)
        entry = next(x for x in manifest["files"] if x["path"] == name)
        if sha(assets / name) != entry["sha256"]:
            raise ValueError(f"Hash mismatch: {name}")
    write(assets / "classes.json", read(assets / "annotations/test.json")["classes"])
    model = build(training["model"])
    model.load_state_dict(torch.load(assets / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    target = Path(cfg["repository"]) / cfg["model_name"]
    (target / "1").mkdir(parents=True, exist_ok=True)
    sample = torch.randn(2, 3, 32, 32)
    torch.onnx.export(
        model,
        (sample,),
        str(target / "1/model.onnx"),
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    onnx.checker.check_model(str(target / "1/model.onnx"))
    session = ort.InferenceSession(
        str(target / "1/model.onnx"), providers=["CPUExecutionProvider"]
    )
    for batch in (1, 2, 7):
        x = torch.randn(batch, 3, 32, 32)
        with torch.no_grad():
            expected = model(x).numpy()
        np.testing.assert_allclose(
            session.run(None, {"input": x.numpy()})[0], expected, rtol=1e-4, atol=1e-5
        )
    text = (
        Path(cfg["template"])
        .read_text()
        .replace('name: "cifar_cnn"', f'name: "{cfg["model_name"]}"')
    )
    (target / "config.pbtxt").write_text(text)
    examples = assets / "examples"
    examples.mkdir(exist_ok=True)
    seen: set[int] = set()
    for item in read(assets / "annotations/test.json")["images"]:
        if item["label"] not in seen:
            store.download(
                f"{cfg['data_prefix']}/{item['file_name']}", examples / f"{item['label_name']}.png"
            )
            seen.add(item["label"])
        if len(seen) == 5:
            break
    write(
        assets / "export_validation.json",
        dict(
            status="passed",
            batches=[1, 2, 7],
            onnx_sha256=sha(target / "1/model.onnx"),
            model_prefix=cfg["model_prefix"],
        ),
    )
    shutil.copyfile(assets / "export_validation.json", "reports/export_validation.json")


if __name__ == "__main__":
    main()
