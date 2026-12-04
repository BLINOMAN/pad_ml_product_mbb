CONFIG ?= configs/data.json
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
	uv run python -m pad_ml_product_mbb.data.ingest --config $(CONFIG) $(DATA_ARGS)
data:
	uv run python -m pad_ml_product_mbb.data.pipeline --config $(CONFIG) $(DATA_ARGS)
