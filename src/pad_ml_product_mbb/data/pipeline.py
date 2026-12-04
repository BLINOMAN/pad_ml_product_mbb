from pad_ml_product_mbb.data import convert, download, publish, split, stats
from pad_ml_product_mbb.data.common import config, prefix
from pad_ml_product_mbb.data.storage import Storage


def main() -> None:
    cfg = config()
    Storage().ensure_new(prefix(cfg))
    for step in (download, convert, split, stats, publish):
        print(f"Step: {step.__name__}", flush=True)
        step.run(cfg)


if __name__ == "__main__":
    main()
