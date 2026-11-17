FROM ghcr.io/astral-sh/uv:0.11.8 AS uv
FROM python:3.11.14-slim-bookworm
COPY --from=uv /uv /uvx /bin/
WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-dev
ARG GIT_COMMIT
ENV GIT_COMMIT=$GIT_COMMIT
CMD ["python", "-m", "pad_ml_product_mbb.modeling.train", "--config", "configs/simple_cnn.yaml"]
