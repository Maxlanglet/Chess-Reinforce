# Serve the web app (play against a trained network) with GPU support.
# Build:  docker build -t chess-reinforce .
# Run:    docker run --rm -p 1080:1080 --gpus all \
#           -e AGENT="mcts:runs/supervised/20261225-170132/checkpoint_203279.pt@400" \
#           -v ./runs:/app/runs:ro chess-reinforce
# Then open http://<host-tailscale-ip>:1080 (or http://127.0.0.1:1080 locally).
#
# The CUDA base matches the torch build in uv.lock (cu132); drop --gpus all for CPU-only.

FROM nvidia/cuda:13.2.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# uv installs its own Python 3.13 (Ubuntu 24.04 ships only 3.12), then the locked dependencies
# into the image (not a mounted venv: the host venv is for the host's Python)
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv python install 3.13 && uv sync --frozen --no-dev --no-install-project

# README.md because pyproject.toml declares it as the package readme (uv sync builds the project)
COPY README.md pyproject.toml ./
COPY src/ src/
COPY scripts/ scripts/
RUN rm -rf scripts/web/node_modules && uv sync --frozen --no-dev

EXPOSE 1080
ENV AGENT="policy:runs/supervised/20261225-170132/checkpoint_203279.pt"

CMD ["sh", "-c", "uv run python scripts/serve_play.py --agent \"${AGENT}\" --host 0.0.0.0 --port ${PORT:-1080}"]
