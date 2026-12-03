FROM python:3.12-slim

# Install minimal runtime tools and the official Ollama binary
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        zstd \
    && curl -fsSL https://ollama.com/install.sh | sh \
    && ollama --version \
    && rm -rf /var/lib/apt/lists/*

# Copy uv binary from official distroless image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Hugging Face Spaces Docker SDK requires running as non-root uid=1000
RUN useradd -m -u 1000 -s /bin/bash appuser \
    && mkdir -p /app /app/data/results /tmp/ollama/models /home/appuser/.ollama \
    && chown -R 1000:1000 /app /tmp/ollama /home/appuser

WORKDIR /app

# Copy dependency manifests and source code with appuser ownership
COPY --chown=1000:1000 pyproject.toml uv.lock README.md ./
COPY --chown=1000:1000 src ./src
COPY --chown=1000:1000 data/models ./data/models
COPY --chown=1000:1000 docker/entrypoint.sh /app/docker/entrypoint.sh
RUN chmod +x /app/docker/entrypoint.sh

# Hybrid Hugging Face Spaces Free (2 vCPU / 16 GB RAM) defaults
ENV HOME=/home/appuser \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_BASE_URL=http://127.0.0.1:11434 \
    OLLAMA_MODELS=/tmp/ollama/models \
    OLLAMA_NUM_PARALLEL=1 \
    OLLAMA_KEEP_ALIVE=10m \
    LOCAL_MODEL=qwen2.5:1.5b \
    CRITIC_MODEL=llama3.2:1b \
    OLLAMA_WARMUP_MODELS=qwen2.5:1.5b,llama3.2:1b \
    DEFAULT_VERIFICATION_MODE=standard \
    MAX_CONCURRENT_REQUESTS=1 \
    MAX_QUEUED_REQUESTS=8 \
    RATE_LIMIT_PER_MINUTE=20 \
    SANDBOX_TIMEOUT_SECONDS=8 \
    ENABLE_API_DOCS=false

USER 1000

# Bake Python runtime dependencies into /app/.venv as uid=1000
RUN uv sync --frozen --no-dev --no-cache

EXPOSE 7860

ENTRYPOINT ["/app/docker/entrypoint.sh"]
