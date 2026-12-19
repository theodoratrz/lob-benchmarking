# Runs the tests and the smoke workflow on the committed real-data sample.
#   docker build -t lob-benchmarking .
#   docker run --rm lob-benchmarking
FROM python:3.12-slim-trixie

# Java for Spark; procps because Spark's scripts call ps; libgomp1 (OpenMP) for LightGBM.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless procps libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
# Default groups: dev + cpu, i.e. the locked CPU-only torch build from the
# PyTorch CPU wheel index (no CUDA libraries; the smoke test runs on CPU).
RUN uv sync --frozen --no-install-project \
    && uv run --no-sync python -c "import torch; assert torch.version.cuda is None, torch.version.cuda; print('torch', torch.__version__)"

COPY . .
CMD ["bash", "-c", "uv run pytest -q && uv run snakemake ingest --cores 2 --configfile configs/smoke.yaml && uv run snakemake --cores 2 --configfile configs/smoke.yaml"]
