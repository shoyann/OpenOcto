FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=egl \
    RERUN_ANALYTICS_ENABLED=false \
    OPENOCTO_ALLOW_PAID_API=false \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv curl ca-certificates libegl1 libgl1 libgles2 libosmesa6 ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml uv.lock requirements.lock.txt README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY openocto ./openocto
COPY operator_tools ./operator_tools
COPY scripts ./scripts

RUN uv sync --frozen --python 3.11

EXPOSE 8765
ENTRYPOINT ["uv", "run", "--frozen", "openocto"]
CMD ["serve", "--host", "127.0.0.1", "--port", "8765"]
