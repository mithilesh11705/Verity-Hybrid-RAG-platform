FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
# Install CPU-only PyTorch first to avoid ~4 GB of NVIDIA CUDA wheels
ENV PYTHONPATH="/install/lib/python3.12/site-packages"
RUN pip install --upgrade pip \
    && pip install --prefix=/install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --prefix=/install .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/install/bin:$PATH" \
    PYTHONPATH="/install/lib/python3.12/site-packages:/app"

RUN groupadd --system --gid 1001 verity \
    && useradd --system --uid 1001 --gid verity --create-home verity

WORKDIR /app

COPY --from=builder /install /install
COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app
COPY evals ./evals
COPY data ./data

RUN mkdir -p /app/var/uploads /app/evals/results && chown -R verity:verity /app/var /app/evals

USER verity

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
