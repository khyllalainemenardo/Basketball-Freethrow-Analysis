# Hosted study workstation (e.g. on Railway). Local use does not need this file.
FROM python:3.12-slim

# OpenCV, which MediaPipe brings with it, needs these system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --extra movenet --no-dev --no-install-project
COPY freethrow ./freethrow
RUN uv sync --locked --extra movenet --no-dev
ENV PATH="/app/.venv/bin:$PATH"

# Download the pinned model checkpoints into the image, not at the first upload.
RUN python -c "from freethrow.adapters import mediapipe_pose, mediapipe_hands, movenet; \
mediapipe_pose._ensure_model(); mediapipe_hands._ensure_model(); movenet._weights()"

# Study data lives on a persistent volume mounted at /data.
# Railway sets PORT and RAILWAY_PUBLIC_DOMAIN.
CMD ["sh", "-c", "exec freethrow web --host 0.0.0.0 --port ${PORT:-8000} --public-host \"$RAILWAY_PUBLIC_DOMAIN\" --root /data/web"]
