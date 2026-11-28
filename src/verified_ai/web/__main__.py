"""CLI entrypoint to launch the Calibrated Consensus Web Studio."""

import uvicorn


def main() -> None:
    """Start the local FastAPI + Uvicorn demo server."""
    print("Starting Calibrated Consensus Web Studio at http://127.0.0.1:8000")
    uvicorn.run("verified_ai.web.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
