#!/usr/bin/env bash
set -euo pipefail

OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-/tmp/ollama/models}"
mkdir -p "${OLLAMA_MODELS_DIR}"

if [[ "${DISABLE_BUILTIN_OLLAMA:-0}" != "1" ]]; then
    echo "[entrypoint] Starting built-in Ollama server on ${OLLAMA_HOST:-127.0.0.1:11434} (models: ${OLLAMA_MODELS_DIR})"
    ollama serve &

    # Background warmup: wait up to 30s for Ollama API, then pull configured models sequentially
    # without blocking FastAPI startup or crashing the web server if any pull fails.
    (
        set +e
        ready=0
        for _ in $(seq 1 30); do
            if curl -fsS "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
                ready=1
                break
            fi
            sleep 1
        done

        if [[ "${ready}" -ne 1 ]]; then
            echo "[entrypoint] Warning: Ollama did not become ready within 30s; skipping model warmup." >&2
            exit 0
        fi

        warmup_list="${OLLAMA_WARMUP_MODELS:-}"
        if [[ -z "${warmup_list}" ]]; then
            exit 0
        fi

        IFS=',' read -ra models <<< "${warmup_list}"
        for raw_model in "${models[@]}"; do
            # Trim leading/trailing whitespace
            m="${raw_model#"${raw_model%%[![:space:]]*}"}"
            m="${m%"${m##*[![:space:]]}"}"
            if [[ -z "${m}" ]]; then
                continue
            fi
            echo "[entrypoint] Warming up Ollama model: ${m}"
            if ollama pull "${m}"; then
                echo "[entrypoint] Ready: ${m}"
            else
                echo "[entrypoint] Warning: failed to pull model '${m}'; continuing without crashing web server." >&2
            fi
        done
    ) &
else
    export OLLAMA_WARMUP_MODELS=""
    echo "[entrypoint] DISABLE_BUILTIN_OLLAMA=1 detected — running in BYOK / external LLM mode only (warmup disabled)."
fi

PORT_TO_BIND="${PORT:-7860}"
echo "[entrypoint] Starting Calibrated Consensus Web Studio on 0.0.0.0:${PORT_TO_BIND}"
exec uv run --no-sync uvicorn verified_ai.web.app:app --host 0.0.0.0 --port "${PORT_TO_BIND}"
