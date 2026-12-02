CONFIG ?= configs/grid.yaml
DATA_CONFIG ?= configs/data.json
export GIT_COMMIT := $(shell git rev-parse HEAD)
DATA_ARGS ?=
.PHONY: setup check test s3-up s3-down ingest data
setup:
	uv sync --locked
	uv run pre-commit install
check:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy .
test:
	uv run pytest
s3-up:
	docker compose up -d --wait rustfs
	docker compose run --rm s3-init
s3-down:
	docker compose down
ingest:
	uv run python -m pad_ml_product_mbb.data.ingest --config $(DATA_CONFIG) $(DATA_ARGS)
data:
	uv run python -m pad_ml_product_mbb.data.pipeline --config $(DATA_CONFIG) $(DATA_ARGS)

.PHONY: infra-up infra-down experiments
infra-up:
	docker compose build trainer mlflow
	docker compose up -d --wait rustfs mlflow
	docker compose run --rm s3-init
infra-down:
	docker compose down
experiments:
	uv run python -m pad_ml_product_mbb.modeling.grid --config $(CONFIG)

SERVING_CONFIG ?= configs/serving.json
.PHONY: export serve-up serve-down verify load-test
export:
	uv run python -m pad_ml_product_mbb.serving.export --config $(SERVING_CONFIG)
serve-up:
	docker compose up -d --build --wait triton api
serve-down:
	docker compose down
verify:
	uv run python -m pad_ml_product_mbb.serving.evaluate verify --config $(SERVING_CONFIG)
load-test:
	uv run python -m pad_ml_product_mbb.serving.evaluate load --config $(SERVING_CONFIG)

.PHONY: demo-up demo-down
demo-up:
	docker compose up -d --build --wait triton api demo
demo-down:
	docker compose down
