# syntax=docker/dockerfile:1
#
# CavStudio agent with the PyTorch engine on CPU: the agent plus Python 3.12
# and PyTorch's CPU wheels (download.pytorch.org/whl/cpu, no CUDA libraries).
# The agent reports two engines, native and pytorch, and trains the units the
# control sends to either. Build context: the repository root.
#
#   docker build -f docker/agent-torch.Dockerfile -t cav-studio-agent-torch .
#   docker run -d -e CAV_STUDIO_SERVER=http://<control>:7700 \
#       -e CAV_STUDIO_CODE=XXXX-XXXX -v cav-agent-torch:/var/lib/cav-studio-agent \
#       cav-studio-agent-torch
#
# Same entrypoint, user, volume and variables as agent.Dockerfile, plus
# CAV_STUDIO_PYTHON (the venv's Python). The worker's threads follow
# CAV_STUDIO_TORCH_THREADS, else RAYON_NUM_THREADS.

FROM rust:1-bookworm AS build
WORKDIR /src/rust
COPY rust/ /src/rust/
COPY torch/cav_studio_torch/ /src/torch/cav_studio_torch/
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/src/rust/target,sharing=locked \
    cargo build --release --locked -p cav-studio-agent \
    && install -m 0755 target/release/cav-studio-agent /usr/local/bin/cav-studio-agent

FROM python:3.12-slim-bookworm
# Another index or version: --build-arg TORCH_VERSION=2.16.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    python -m venv /opt/torch-venv \
    && /opt/torch-venv/bin/pip install --index-url "$TORCH_INDEX" "torch${TORCH_VERSION:+==$TORCH_VERSION}" \
    && /opt/torch-venv/bin/pip install numpy safetensors
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --home-dir /var/lib/cav-studio-agent \
        --create-home --shell /usr/sbin/nologin cavstudio
COPY --from=build /usr/local/bin/cav-studio-agent /usr/local/bin/cav-studio-agent
ENV CAV_STUDIO_DATA_DIR=/var/lib/cav-studio-agent \
    CAV_STUDIO_PYTHON=/opt/torch-venv/bin/python \
    RUST_LOG=info
USER cavstudio
WORKDIR /var/lib/cav-studio-agent
VOLUME ["/var/lib/cav-studio-agent"]
ENTRYPOINT ["cav-studio-agent"]
